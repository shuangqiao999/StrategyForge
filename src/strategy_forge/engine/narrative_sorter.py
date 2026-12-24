"""Narrative Sorter — LLM-based story character classification for narrative mode.

For texts with many entities (>60), splits entity list into batches and makes
multiple LLM calls to avoid output truncation. Each batch covers ~60 entities.
Results are merged and returned as a single intel_list-compatible structure.
"""
from __future__ import annotations

import asyncio
import contextlib
import logging
from typing import Any

logger = logging.getLogger(__name__)

_NARRATIVE_SORT_PROMPT = """你是故事编辑。基于文本概览，归并以下实体列表中同一角色的不同称呼，并整理层级关系。

## 文本概览（文本多处采样，供你感知文风与故事基调）
{text_overview}

## 本批实体统计（频次 = 全文出现次数，覆盖粒度 = 散布在多少分块中）
{entity_stats}

## 本批实体名称（必须全部出现在输出中，不得遗漏）
{entity_names}

## 任务
1. 合并同一角色的不同称呼：简称→全名、英文名→中文名、职务头衔→对应人物
2. 纯文字头衔如有具体人物在上下文中，作为该人物的别名，不单独创建角色
3. 参考实体统计中的"类型"字段：Location/Place/地名、Position/职位/职务、Document/文档/文件等纯背景元素，若与列表中某人物/组织有明显归属关系（如某职位由某人担任），归入其 aliases；否则保留原名并在 reason 中简述
4. 同一实体的不同写法只保留一个规范名条目，其余全部列入 aliases，不得拆成多个条目

## 归并示例
正确：
  {example_good}

错误（禁止）：
  {example_bad}

## 输出 JSON（仅 JSON，不要 markdown）
{{"entities": [
  {{"name": "规范名", "aliases": ["简称", ...], "reason": "≤15字说明"}}
]}}

只返回 JSON。"""

_ENTITY_BATCH_SIZE = 60


def _merge_alias_entries(entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """跨批次别名去重合并。

    同一角色"王建国/王总理"分属两批时会成为两个独立条目 → 故事里重复人物。
    合并规则：两条目的 name/aliases 有交集（A 的 aliases 含 B 的 name 或反之）
    → 合并为一条：name 取先出现者，aliases 取并集，parent/role 保留各自非空者，
    sub_entities 取并集（保序去重）。
    """
    merged: list[dict[str, Any]] = []
    for e in entries:
        name = str(e.get("name", "") or "").strip()
        if not name:
            continue
        aliases = [str(a).strip() for a in (e.get("aliases") or []) if str(a).strip()]
        e_keys = {name, *aliases}
        target: dict[str, Any] | None = None
        for m in merged:
            m_keys = {m["name"], *(m.get("aliases") or [])}
            if e_keys & m_keys:
                target = m
                break
        if target is None:
            merged.append({
                "name": name,
                "aliases": aliases,
                "role": str(e.get("role", "") or ""),
                "parent": e.get("parent"),
                "sub_entities": list(e.get("sub_entities") or []),
            })
            continue
        # 并入先出现的条目：name 不变，别名取并集（含被并入条目的规范名）
        if name != target["name"] and name not in target["aliases"]:
            target["aliases"].append(name)
        for a in aliases:
            if a and a not in target["aliases"]:
                target["aliases"].append(a)
        if not target.get("parent") and e.get("parent"):
            target["parent"] = e.get("parent")
        if not target.get("role") and e.get("role"):
            target["role"] = str(e.get("role", "") or "")
        for s in (e.get("sub_entities") or []):
            if s and s not in target["sub_entities"]:
                target["sub_entities"].append(s)
    return merged


async def sort_narrative_entities(
    source: str,
    entity_names: list[str],
    client: Any,
    max_source_chars: int = 20000,
    entity_frequencies: dict[str, int] | None = None,
    entity_chunk_coverage: dict[str, int] | None = None,
    chunk_texts: list[str] | None = None,
    entity_types: dict[str, str] | None = None,
    log_fn: Any = None,
) -> list[dict[str, Any]]:
    if not source or not entity_names:
        return []

    freq = entity_frequencies or {}
    cov = entity_chunk_coverage or {}
    chunks = chunk_texts or []
    etypes = entity_types or {}
    import math

    def _score(name: str) -> float:
        f = freq.get(name, 0)
        c = cov.get(name, 0)
        return f * (1.0 + math.log(c + 1.0))

    # ── Build text overview (once, shared by all batches) ──
    if len(source) > max_source_chars and chunks:
        n = len(chunks)
        indices = [0]
        if n >= 4:
            indices.extend([n // 4, n // 2, 3 * n // 4])
        if n - 1 not in indices:
            indices.append(n - 1)
        samples = []
        for idx in indices:
            if idx < n:
                samples.append(f"[文本样本·第{idx+1}/{n}块]\n{chunks[idx][:1200]}")
        text_overview = "\n\n---\n\n".join(samples)
    elif len(source) > max_source_chars:
        src_len = len(source)
        samples = [source[:3000], source[src_len//4: src_len//4+3000],
                   source[src_len//2: src_len//2+3000], source[3*src_len//4: 3*src_len//4+3000]]
        text_overview = "\n\n---\n\n".join(f"[位置{i}]\n{s}" for i, s in enumerate(samples))
    else:
        text_overview = source[:max_source_chars]

    # ── Split entities into batches ──
    if len(entity_names) <= _ENTITY_BATCH_SIZE:
        batches = [list(entity_names)]
    else:
        # Sort by importance so each batch gets a representative mix
        ranked = sorted(entity_names, key=_score, reverse=True)
        batches = [ranked[i:i + _ENTITY_BATCH_SIZE]
                   for i in range(0, len(ranked), _ENTITY_BATCH_SIZE)]

    from strategy_forge.core.config import config
    from strategy_forge.core.llm_client import Message

    from ._utils import extract_text as _extract_text
    from ._utils import parse_json as _parse_json

    def _warn(msg: str) -> None:
        """优先经调用方 log_fn 告警（前端可见），未提供时退回 logger。"""
        if log_fn is not None:
            with contextlib.suppress(Exception):
                log_fn("graph", msg)
        logger.warning("[NarrativeSorter] %s", msg)

    async def _sort_one_batch(batch_names: list[str]) -> list[dict[str, Any]]:
        # Build stats for this batch only
        scored = sorted(batch_names, key=_score, reverse=True)
        stat_lines = []
        for i, name in enumerate(scored, 1):
            f = freq.get(name, 0)
            c = cov.get(name, 0)
            t = etypes.get(name, "")
            type_tag = f", 类型={t}" if t else ""
            if f > 0 or c > 0:
                stat_lines.append(f"{i}. {name} （频次={f}, 覆盖={c}块{type_tag}）")
            else:
                stat_lines.append(f"{i}. {name} （频次=?, 覆盖=?{type_tag}）")

        prompt = _NARRATIVE_SORT_PROMPT.format(
            text_overview=text_overview,
            entity_stats="\n".join(stat_lines),
            entity_names=", ".join(batch_names),
            example_good=(
                '{"name": "王建国", "aliases": ["王总理", "王主席"], "reason": "核心决策者，贯穿全文"}\n'
                '  {"name": "北境共和国", "aliases": ["北境"], "reason": "国家名，统一规范名"}\n'
                '  {"name": "民族复兴党", "aliases": ["复兴党"], "reason": "组织名，归并简称"}\n'
                '  {"name": "宪法法院", "aliases": ["法院"], "reason": "机构名，归并简称"}'
            ),
            example_bad=(
                '{"name": "共和国", "aliases": [], "reason": "国家"}  ← 与"北境共和国"是同一实体，却未归并别名\n'
                '  {"name": "北境", "aliases": [], "reason": "地名"}    ← 应与"北境共和国"合并为一条\n'
                '  {"name": "总理", "aliases": [], "reason": "职务"}    ← 职务名，应作王建国的别名'
            ),
        )
        batch_label = f"[NarrativeSorter batch {len(batch_names)} entities]"

        # 批次失败重试一次；仍失败则整批按角色原样保留（不做别名归并），
        # 不再静默 return []——旧版 >60 实体时一次 LLM 失败即丢掉整批 ≤60 个实体。
        last_err: Any = "unknown"
        for attempt in (1, 2):
            try:
                resp = await client.chat_json(
                    [Message(role="user", content=prompt)],
                    system="你是故事编辑，输出结构化 JSON。只输出 JSON。",
                    schema_name="narrative_sort", temperature=0,
                    max_tokens=config.deduction_intel_max_tokens,
                )
                raw = _extract_text(resp)
                data = _parse_json(raw)
                if isinstance(data, list):
                    data = {"entities": data}
                if not isinstance(data, dict):
                    raise ValueError(f"LLM 返回非对象结构: {type(data).__name__}")
                entities = data.get("entities", [])
                if not isinstance(entities, list):
                    raise ValueError("entities 不是列表")
                result: list[dict[str, Any]] = []
                for e in entities:
                    if not isinstance(e, dict):
                        continue
                    name = str(e.get("name", "")).strip()
                    if not name:
                        continue
                    aliases = e.get("aliases", [])
                    if isinstance(aliases, list):
                        aliases = [str(a).strip() for a in aliases if str(a).strip()]
                    else:
                        aliases = []
                    result.append({
                        "name": name,
                        "aliases": aliases,
                        "role": str(e.get("reason", ""))[:80],
                        "parent": e.get("parent"),
                        "sub_entities": e.get("sub_entities", []),
                    })
                if not result:
                    raise ValueError("entities 解析结果为空")
                return result
            except Exception as e:
                last_err = e
                logger.warning("%s 第 %d 次尝试失败: %s", batch_label, attempt, e)
        _warn(f"{batch_label} 重试后仍失败，{len(batch_names)} 个实体按原样保留"
              f"（不做别名归并）: {last_err}")
        return [
            {"name": n, "aliases": [], "role": "", "parent": None, "sub_entities": []}
            for n in batch_names
        ]

    # ── Run all batches concurrently (上限由全局 Semaphore 控制) ──
    all_results: list[dict[str, Any]] = []
    gathered = await asyncio.gather(*(_sort_one_batch(b) for b in batches))
    for r in gathered:
        if r:
            all_results.extend(r)

    # ── 跨批次别名去重：同一角色分属两批（如 王建国/王总理）时合并为一条 ──
    before = len(all_results)
    all_results = _merge_alias_entries(all_results)

    if len(batches) > 1:
        logger.info("[NarrativeSorter] %d batches → %d entities（跨批合并 %d→%d）",
                    len(batches), len(all_results), before, len(all_results))
    return all_results
