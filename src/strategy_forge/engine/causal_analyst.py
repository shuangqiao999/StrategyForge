"""P4: 反事实差分分析——正典基线 + 故事因果 + 差分报告（反事实推演四期）。

反事实推演结束后，以"分析师视角"对比两个世界：
  - 正典基线（canon baseline）：源文本 T0 之后的原史。分析师专属视角——
    证据视界只约束推演智能体（不得知道未来），报告必须知道"原史本来
    会怎样"才能解释"分歧在哪里"；
  - 反事实世界：推演行动序列与终局状态；
  - 故事因果（story causality）：LLM 尽力抽取带置信度的"因→果"链。
    与模拟期 CAUSED 边（Event→Entity 的指标影响，确定性）相区别：
    故事因果是叙事级因果，best-effort + 可降级——LLM 失败返回
    degraded payload，不阻断报告主链路。

产物：
  - report_payload["counterfactual_diff"]（前端/API 展示）
  - story_causality.json sidecar（与图库同目录，沿用 provenance.json
    的零 schema 迁移路线；原子写）
"""
from __future__ import annotations

import json
import logging
from collections.abc import Callable
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

_ANALYST_SYSTEM = (
    "你是反事实推演的「分析师」。推演已经结束，你的任务是对比两个世界："
    "正典基线（T0 之前的原史在假设下本应延续的轨迹）与反事实世界"
    "（推演实际跑出的结果）。你只能依据给出的材料推理，不得虚构材料中"
    "不存在的推演内容。输出单个 JSON 对象，不要输出任何其他文本。"
)

_DIFF_PROMPT_TEMPLATE = """【推演设定】
- 分支点（T0）：{branch_desc}
- 反事实假设：{hypothesis_desc}
- 说明：推演智能体只知道 T0 之前的历史；你（分析师）可以看到 T0
  之后的原史片段——那是正典基线，用于解释"分歧在哪里、原史本来会怎样"。

【正典基线——T0 之后的原史片段】（分析师专属视角）
{canon_fragments}

【分支点之后的原史回目】
{canon_chapters}

【反事实世界——推演行动序列】
{rounds_evidence}

【反事实世界——终局状态】（量化模式才有）
{states_evidence}

请输出如下结构的 JSON 对象：
{{
  "canon_baseline_summary": "T0 之后原史轨迹的概括（1-3 句）",
  "divergences": [
    {{"round": 推演轮号整数, "actor": "行动者", "action": "做了什么",
      "canon_counterpart": "原史中对应的走向（如有）", "impact": "high|medium|low"}}
  ],
  "causal_chain": [
    {{"cause": "原因（事件/决策）", "effect": "结果（故事级后果）",
      "confidence": 0.0到1.0, "note": "简要说明"}}
  ],
  "canon_events_affected": [
    {{"canon_event": "原史事件", "outcome": "unlikely_to_happen|different|unchanged",
      "reason": "理由", "confidence": 0.0到1.0}}
  ],
  "new_timeline": ["反事实世界独有的重大事件（按序）"],
  "outcome_summary": "两个世界结局的最终判定（1-3 句）"
}}

要求：
- divergences 与 causal_chain 必须基于行动序列与正典片段，标明轮号；
- confidence 反映因果证据强度（0-1），证据不足给低分；
- 假设缺失时 divergences 聚焦分支点本身：原史在 T0 的走向 vs 推演的走向；
- 最多各 30 条，宁缺毋滥。"""


def _as_int(v: Any) -> int | None:
    try:
        return int(v)
    except (TypeError, ValueError):
        return None


def _as_conf(v: Any) -> float:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return 0.5
    return max(0.0, min(1.0, f))


def _rounds_evidence(rounds: list, agents: list | None,
                     max_chars: int = 6000) -> str:
    """推演行动序列 → 证据文本（agent_id→名称映射，单条 200 字截断）。"""
    name_map = {getattr(a, "entity_id", ""): getattr(a, "name", "")
                for a in (agents or [])}
    lines: list[str] = []
    total = 0
    for rnd in (rounds or []):
        rn = getattr(rnd, "round_number", 0)
        for act in (getattr(rnd, "actions", []) or []):
            content = (getattr(act, "content", "") or "").strip()
            if not content:
                continue
            aid = getattr(act, "agent_id", "") or ""
            nm = name_map.get(aid) or (aid[:8] if aid else "?")
            atype = getattr(act, "action_type", "") or ""
            line = f"[轮{rn}] {nm}({atype}): {content[:200]}"
            if total + len(line) > max_chars:
                lines.append("…（后续行动从略）")
                return "\n".join(lines)
            lines.append(line)
            total += len(line)
    return "\n".join(lines)


def _states_evidence(states: dict | None, rule_engine: Any,
                     max_chars: int = 2500) -> str:
    """终局状态 → 证据文本（量化模式；叙事模式 states 为空 → 空串）。"""
    if not states:
        return ""
    lines: list[str] = []
    total = 0
    for eid, st in states.items():
        nm = getattr(st, "name", "") or str(eid)[:8]
        metrics = getattr(st, "metrics", {}) or {}
        alive = True
        if rule_engine is not None:
            try:
                alive = bool(rule_engine.is_alive(st))
            except Exception:
                alive = True
        try:
            ms = " ".join(f"{k}={round(float(v), 1)}"
                          for k, v in list(metrics.items())[:12])
        except (TypeError, ValueError):
            ms = ""
        line = f"{nm}{'[已出局]' if not alive else ''}: {ms}".rstrip(": ")
        if total + len(line) > max_chars:
            lines.append("…（其余实体从略）")
            break
        lines.append(line)
        total += len(line)
    return "\n".join(lines)


def _canon_query(hypothesis: str, branch_title: str,
                 agents: list | None) -> str:
    """正典片段检索 query：假设优先，辅以分支点与核心行动者名。"""
    parts = [hypothesis, branch_title]
    names = [getattr(a, "name", "") for a in (agents or [])[:6]]
    parts.append(" ".join(n for n in names if n))
    return " ".join(p for p in parts if p)[:300]


def _canon_chapter_titles(preprocessor: Any,
                          branch_chapter_index: int | None) -> list[str]:
    """分支点（含）之后的原史回目清单——正典骨架（片段缺失时的兜底证据）。"""
    res = getattr(preprocessor, "result", None) if preprocessor else None
    chapters = getattr(res, "chapters", []) or []
    out: list[str] = []
    for c in chapters:
        if not isinstance(c, dict):
            continue
        idx = _as_int(c.get("index"))
        if idx is None:
            continue
        if branch_chapter_index is not None and idx < branch_chapter_index:
            continue
        t = str(c.get("title", "") or "").strip()
        if t:
            out.append(t)
    return out[:40]


def _normalize_diff(data: dict, base: dict) -> dict:
    """LLM 输出 → 规范化 payload（类型/长度/枚举钳制；坏字段静默丢弃）。"""
    out = dict(base)
    for key in ("canon_baseline_summary", "outcome_summary"):
        v = data.get(key)
        if isinstance(v, str) and v.strip():
            out[key] = v.strip()[:2000]
    nt = data.get("new_timeline")
    if isinstance(nt, list):
        out["new_timeline"] = [str(x).strip()[:300] for x in nt
                               if str(x).strip()][:20]
    divs = data.get("divergences")
    if isinstance(divs, list):
        items = []
        for d in divs[:30]:
            if not isinstance(d, dict):
                continue
            impact = str(d.get("impact", "") or "").strip().lower()
            if impact not in ("high", "medium", "low"):
                impact = "medium"
            item = {
                "round": _as_int(d.get("round")),
                "actor": str(d.get("actor", "") or "").strip()[:100],
                "action": str(d.get("action", "") or "").strip()[:500],
                "canon_counterpart": str(
                    d.get("canon_counterpart", "") or "").strip()[:500],
                "impact": impact,
            }
            if item["action"] or item["canon_counterpart"]:
                items.append(item)
        out["divergences"] = items
    chain = data.get("causal_chain")
    if isinstance(chain, list):
        items = []
        for c in chain[:30]:
            if not isinstance(c, dict):
                continue
            cause = str(c.get("cause", "") or "").strip()
            effect = str(c.get("effect", "") or "").strip()
            if not cause or not effect:
                continue
            items.append({
                "cause": cause[:300], "effect": effect[:300],
                "confidence": _as_conf(c.get("confidence")),
                "note": str(c.get("note", "") or "").strip()[:300],
            })
        out["causal_chain"] = items
    affected = data.get("canon_events_affected")
    if isinstance(affected, list):
        items = []
        for c in affected[:30]:
            if not isinstance(c, dict):
                continue
            ev = str(c.get("canon_event", "") or "").strip()
            if not ev:
                continue
            outcome = str(c.get("outcome", "") or "").strip().lower()
            if outcome not in ("unlikely_to_happen", "different", "unchanged"):
                outcome = "different"
            items.append({
                "canon_event": ev[:300], "outcome": outcome,
                "reason": str(c.get("reason", "") or "").strip()[:500],
                "confidence": _as_conf(c.get("confidence")),
            })
        out["canon_events_affected"] = items
    return out


async def analyze_counterfactual_diff(
    *,
    hypothesis: str = "",
    branch_title: str = "",
    branch_chapter_index: int | None = None,
    rounds: list | None = None,
    agents: list | None = None,
    states: dict | None = None,
    rule_engine: Any = None,
    preprocessor: Any = None,
    client: Any = None,
    log_fn: Callable[[str, str], None] | None = None,
) -> dict:
    """反事实差分分析主入口（best-effort，失败降级不抛）。

    返回 payload 键：degraded / reason（降级时）/ hypothesis /
    branch_title / branch_chapter_index / canon_baseline_summary /
    divergences / causal_chain / canon_events_affected / new_timeline /
    outcome_summary / canon_fragments_count。
    """
    _log = log_fn or (lambda p, m: None)
    hypothesis = (hypothesis or "").strip()
    branch_title = (branch_title or "").strip()

    # 1. 正典基线检索（分析师专属：retrieve_for_report 不应用证据视界）
    canon_fragments: list[str] = []
    retrieve = getattr(preprocessor, "retrieve_for_report", None)
    if retrieve is not None:
        q = _canon_query(hypothesis, branch_title, agents)
        if q:
            try:
                canon_fragments = list(retrieve(q, top_k=8) or [])
            except Exception as e:
                logger.warning("[CausalAnalyst] 正典片段检索失败（降级）: %s", e)
    canon_chapters = _canon_chapter_titles(preprocessor, branch_chapter_index)

    base: dict[str, Any] = {
        "degraded": False,
        "hypothesis": hypothesis,
        "branch_title": branch_title,
        "branch_chapter_index": branch_chapter_index,
        "canon_baseline_summary": "",
        "divergences": [],
        "causal_chain": [],
        "canon_events_affected": [],
        "new_timeline": [],
        "outcome_summary": "",
        "canon_fragments_count": len(canon_fragments),
    }
    if not (hypothesis or branch_title):
        base["degraded"] = True
        base["reason"] = "无反事实假设且无分支点"
        return base

    # 2. LLM 分析（best-effort）
    if client is None:
        try:
            from strategy_forge.core.llm_client import DeductionLLMClient
            client = DeductionLLMClient()
        except Exception as e:
            base["degraded"] = True
            base["reason"] = f"LLM 客户端不可用: {e}"[:300]
            return base

    from strategy_forge.core.config import config
    try:
        max_tokens = max(2000, int(config.deduction_report_max_tokens))
    except Exception:
        max_tokens = 4000

    branch_desc = (f"「{branch_title}」（第 {branch_chapter_index + 1} 章）"
                   if branch_chapter_index is not None and branch_title
                   else (branch_title or "未指定"))
    prompt = _DIFF_PROMPT_TEMPLATE.format(
        branch_desc=branch_desc,
        hypothesis_desc=hypothesis or "未提供（仅分支点推演）",
        canon_fragments="\n\n".join(
            f"〔片段{i + 1}〕{f}" for i, f in enumerate(canon_fragments)
        ) or "（未检索到片段——请依据回目与行动序列推断）",
        canon_chapters="、".join(canon_chapters) or "（无）",
        rounds_evidence=_rounds_evidence(rounds or [], agents) or "（无行动记录）",
        states_evidence=_states_evidence(states, rule_engine) or "（叙事模式或无状态数据）",
    )

    try:
        resp = await client.chat(
            [{"role": "user", "content": prompt}],
            system=_ANALYST_SYSTEM, max_tokens=max_tokens, temperature=0.3)
        raw = getattr(resp, "content", "") or ""
    except Exception as e:
        logger.warning("[CausalAnalyst] LLM 分析失败（降级）: %s", e)
        base["degraded"] = True
        base["reason"] = f"{type(e).__name__}: {e}"[:300]
        _log("report", f"⚠ 反事实差分分析降级（{base['reason']}）")
        return base

    from ._utils import extract_json
    data = extract_json(raw)
    if not isinstance(data, dict) or not data:
        base["degraded"] = True
        base["reason"] = "LLM 输出无法解析为 JSON"
        _log("report", "⚠ 反事实差分分析降级（输出解析失败）")
        return base

    diff = _normalize_diff(data, base)
    _log("report",
         f"反事实差分分析: {len(diff['divergences'])} 个分歧点, "
         f"{len(diff['causal_chain'])} 条故事因果, "
         f"{len(diff['canon_events_affected'])} 个受影响原史事件")
    return diff


def save_story_causality(graph: Any, diff: dict) -> Path | None:
    """故事因果 → story_causality.json sidecar（图库同目录，原子写）。

    与模拟期 CAUSED 边（Event→Entity 指标影响，确定性、入 Kuzu）相区别：
    故事因果是叙事级"因→果"链（带置信度、LLM 尽力抽取），走 sidecar
    零 schema 迁移路线（同 P1 provenance.json）。空因果链不写文件。
    """
    chain = (diff or {}).get("causal_chain") or []
    if not chain or graph is None:
        return None
    db_dir = getattr(graph, "db_dir", None)
    if db_dir is None:
        return None
    payload = {
        "version": 1,
        "note": ("故事因果（叙事级，LLM 尽力抽取带置信度）——与推演图谱 "
                 "CAUSED 边（Event→Entity 指标影响）相区别"),
        "branch_title": (diff or {}).get("branch_title", ""),
        "hypothesis": (diff or {}).get("hypothesis", ""),
        "causal_chain": chain,
    }
    try:
        p = Path(db_dir) / "story_causality.json"
        tmp = p.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=1),
                       encoding="utf-8")
        tmp.replace(p)
        return p
    except Exception as e:
        logger.warning("[CausalAnalyst] story_causality.json 写入失败: %s", e)
        return None
