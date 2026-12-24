"""Phase 2: GraphRAG — entity-driven extraction with hybrid retrieval.

Supports two modes:
  - With preprocessor: high-freq entities → LanceDB retrieval → targeted LLM extract
  - Without preprocessor (fallback): semantic chunk → per-chunk LLM extract
"""
from __future__ import annotations

import asyncio
import json
import logging
import re
from collections.abc import Callable
from string import Template
from typing import Any

from strategy_forge.storage.graph_store import DeductionGraphStore

from .models import Ontology
from .preprocessor import DeductionPreprocessor
from ._utils import extract_text as _extract_text, extract_json
from strategy_forge.core.llm_client import LLMConnectionError

logger = logging.getLogger(__name__)


_EXTRACT_PROMPT = """从以下文本中抽取实体和关系的三元组，返回 JSON 数组。

## 全文概览（多处采样，供你感知文本主题与角色关系）
$text_overview

## 实体类型（仅使用以下类型）
$entity_types

## 关系类型（仅使用以下类型）
$relation_types

## 候选实体清单（命名是否强制以「重要约束」为准）
$candidate_entities

## 重要约束
$entity_constraint

## 别名映射表（发现别名时必须归一化为标准名）
$alias_map

## 输出格式 — 必须是纯 JSON 对象
{
  "entities": [{"entity": "实体名", "type": "类型", "description": "简短描述"}],
  "relations": [{"source": "实体A", "target": "实体B", "relation": "关系名", "evidence": "原文证据"}]
}

## 规则
1. entity 字段的命名必须满足「重要约束」的要求（白名单模式下禁止新增白名单外实体；无限制模式下可自由命名但鼓励复用候选名）
2. 若发现别名，映射为标准名后再写入
3. 每个三元组需要 evidence（原文证据）
4. 仅提取本文本片段中实际出现的实体和关系——不要输出候选清单中在本文本内未出现的实体名
5. 如果以上实体类型无一匹配该实体的本质特征，type 字段请填 "_UNKNOWN"
6. relation 字段优先用体现「盟友/对手」极性的动词（结盟/同盟/安全承诺/合作/援助/支持 = 盟友向；对抗/制裁/封锁/遏制/战争/威胁/冲突 = 对手向），避免只写「签署协议」「影响」等无法判断敌友的中性词

## 正确示例
文本片段："A国商务部将X科技等多家新兴市场科技企业列入贸易限制清单"
→ {"entities": [{"entity": "A国", "type": "国家", "description": "实施贸易限制的主权国家"}], "relations": [{"source": "A国", "target": "X科技", "relation": "制裁", "evidence": "将...列入清单"}]}

## 错误示例（禁止）
文本片段："全球经济增长率从3.4%下降至2.8%"
→ 不应输出任何实体——经济指标不是博弈主体

【重要】只返回纯JSON数组。不要```json代码块。不要任何解释文字。

## 文本
$text"""


async def build_graph(
    source: str,
    graph: DeductionGraphStore,
    ontology: Ontology | None,
    log_fn: Callable[[str, str], None],
    preprocessor: DeductionPreprocessor | None = None,
    entity_aliases: dict[str, Any] | None = None,
) -> None:
    """构建知识图谱。

    P1-3: 新增可选 entity_aliases（标准名 → 别名集合，来自预处理器的
    高频实体聚合），传入后抽取阶段会做别名归一（写库前经反向索引归一到
    标准名，保证同一实体不会因别名分裂成两个 ID），且 prompt 会注入真实
    的候选清单/别名映射而非"(无限制)"/"{}"。
    """
    from strategy_forge.core.llm_client import DeductionLLMClient as LLMClient
    from strategy_forge.core.llm_client import Message
    from strategy_forge.core.config import config
    from strategy_forge.core.providers import registry as _reg

    client = LLMClient()

    entity_type_names = [e.name for e in ontology.entities] if ontology else [
        "Person", "Organization", "Event", "Concept", "Location"
    ]
    # P2-19: 确保 _UNKNOWN 在所有类型列表中（graph_builder prompt 中的安全阀）。
    # 旧版条件 `len(...) < 10` 在类型数 ≥10 时不注入 → LLM 被迫给无法归类
    # 的实体硬套类型。改为"缺则补"：有无本体都应保留安全阀。
    if "_UNKNOWN" not in entity_type_names:
        entity_type_names.append("_UNKNOWN")
    relation_type_names = [r.name for r in ontology.relations] if ontology else [
        "works_for", "involved_in", "located_in", "opposes", "supports"
    ]

    if preprocessor and preprocessor.result:
        result = preprocessor.result
        log_fn("graph", f"全量语义分块抽取: {len(result.chunks)} 个语义块")
        await _extract_from_chunks(
            client=client, chunks=result.chunks, graph=graph, log_fn=log_fn,
            entity_types=entity_type_names, relation_types=relation_type_names,
            entity_aliases=entity_aliases,
        )
    else:
        # ── 回退模式: 全量语义分块 (无预处理器时) ──
        from strategy_forge.core.chunker import TextChunker
        from strategy_forge.core.providers import registry as _reg
        _cs = max(256, _reg.chunk_size)
        chunker = TextChunker(strategy="paragraph", max_chunk_size=_cs)
        chunks = [c.content for c in chunker.chunk(source)]
        log_fn("graph", f"回退模式: {len(chunks)} 个语义块")
        await _extract_from_chunks(
            client=client, chunks=chunks, graph=graph, log_fn=log_fn,
            entity_types=entity_type_names, relation_types=relation_type_names,
            entity_aliases=entity_aliases,
        )


async def _extract_from_chunks(
    client, chunks, graph, log_fn,
    entity_types, relation_types,
    entity_aliases: dict[str, Any] | None = None,
) -> None:
    from strategy_forge.core.config import config
    from strategy_forge.core.providers import registry as _reg
    from strategy_forge.core.llm_client import Message

    # P1-3: 反向别名词典（别名 → 标准名）驱动系统提示与写库前归一。
    # 旧版 system prompt 声称"禁止新增白名单外实体"但 candidate_entities
    # 实际渲染为"(无限制)"、alias_map 渲染为"{}"——prompt 自相矛盾。
    rev_alias: dict[str, str] = {}
    if entity_aliases:
        rev_alias = _build_reverse_alias(entity_aliases)
        system = ("你是知识图谱构建专家。严格从候选实体清单中抽取实体和关系三元组——"
                  "禁止新增候选清单之外的实体名；发现别名时按别名映射表归一为标准名。只输出 JSON。")
        _candidate = ", ".join(sorted(rev_alias.keys()))
        _alias_map = json.dumps(
            {std: sorted(v) for std, v in entity_aliases.items() if v},
            ensure_ascii=False)
        _constraint = "提取实体时只能使用候选清单中的标准名；发现清单内实体的别名时，按别名映射表归一后写入标准名。"
    else:
        system = ("你是知识图谱构建专家。从文本中抽取实体和关系三元组，实体命名尽量复用"
                  "候选清单中的标准名。只输出 JSON。")
        _candidate = "(无限制)"
        _alias_map = "{}"
        _constraint = "提取实体时优先使用上述清单中的标准名；若清单为空或无匹配，可根据文本语义自行命名实体。"

    total_entities = 0
    total_relations = 0
    # 构建全文概览：从 chunks 多处采样
    texts = [(c if isinstance(c, str) else c.content) for c in chunks]
    _n = len(texts)
    _raw = "\n\n---\n\n".join(texts[i][:600] for i in [0, _n//4, _n//2, 3*_n//4, _n-1] if 0 <= i < _n)
    _overview = _raw[:1500] if _raw.strip() else "(无概览)"

    _chunk_base = Template(_EXTRACT_PROMPT).substitute(
        text="__TEXT__",
        text_overview=_overview,
        entity_types=", ".join(entity_types),
        relation_types=", ".join(relation_types),
        candidate_entities=_candidate,
        entity_constraint=_constraint,
        alias_map=_alias_map,
    )

    # 并发抽取（上限由全局 Semaphore 控制），随后按原顺序写库

    async def _chunk_call(text: str) -> str | None:
        try:
            _cap = max(5000, config.deduction_chunk_size)
            resp = await client.chat_json(
                [Message(role="user", content=_chunk_base.replace("__TEXT__", text[:_cap]))],
                system=system, schema_name="graph_extract", temperature=0,
                max_tokens=config.deduction_graph_max_tokens)
            return _extract_text(resp)
        except LLMConnectionError:
            raise
        except Exception as e:
            logger.warning("[Graph] Chunk extract failed: %s", e)
            return None

    texts = [(c if isinstance(c, str) else c.content) for c in chunks]
    contents = await asyncio.gather(*(_chunk_call(t) for t in texts))

    for i, content in enumerate(contents):
        if not content:
            continue
        try:
            entities, relations = _parse_extraction(content)
        except Exception as e:
            logger.warning("[Graph] Chunk %d parse failed: %s", i, e)
            continue
        for ent in entities:
            # P1-3: 写库前别名归一——同一实体的不同写法（如"华府"/"美国"）
            # 经反向索引归一到标准名，避免分裂成两个实体 ID。
            name = rev_alias.get(ent.get("entity", ""), ent.get("entity", ""))
            ent_id = _make_id(name, "")
            graph.upsert_entity(ent_id, name, ent.get("type", ""),
                                ent.get("description", ""))
            total_entities += 1
        for rel in relations:
            # 关系端点同样归一，防止"华府→美国"与"美国→华盛顿"端点分裂
            sname = rev_alias.get(rel.get("source", ""), rel.get("source", ""))
            tname = rev_alias.get(rel.get("target", ""), rel.get("target", ""))
            sid = _make_id(sname, "")
            tid = _make_id(tname, "")
            graph.upsert_relation(sid, tid, rel.get("relation", ""),
                                  evidence=rel.get("evidence", ""))
            total_relations += 1
        _report = f"  块 {i+1}/{len(chunks)}: {len(entities)} 实体, {len(relations)} 关系"
        if relations:
            _sample = [r.get("relation","?") for r in relations[:5]]
            _report += f" | 关系采样: {_sample}"
        log_fn("graph", _report)


def _build_reverse_alias(alias_map: dict[str, set[str]]) -> dict[str, str]:
    """Build O(1) reverse lookup: alias → standardized name."""
    rev: dict[str, str] = {}
    for std_name, aliases in alias_map.items():
        rev[std_name] = std_name
        for a in aliases:
            rev[a] = std_name
    return rev


def _parse_extraction(raw: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    data = extract_json(raw)
    entities: list[dict[str, Any]] = []
    relations: list[dict[str, Any]] = []
    if data is None:
        logger.warning("[Graph] extract_json returned None for raw (len=%d): %.200s", len(raw), raw[:200])
        return entities, relations
    if isinstance(data, dict):
        entities = data.get("entities", [])
        relations = data.get("relations", [])
    elif isinstance(data, list):
        for item in data:
            if isinstance(item, dict):
                if "entity" in item:
                    entities.append(item)
                elif "source" in item:
                    relations.append(item)
    else:
        logger.warning("[Graph] Unexpected parse result type: %s", type(data).__name__)
    return entities, relations


def _make_id(name: str, etype: str) -> str:
    import hashlib
    raw = f"{name}:{etype}".encode()
    return hashlib.md5(raw).hexdigest()[:12]
