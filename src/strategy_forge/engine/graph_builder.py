"""Phase 2: GraphRAG — entity-driven extraction with hybrid retrieval.

Supports two modes:
  - With preprocessor: high-freq entities → vector-store retrieval → targeted LLM extract
  - Without preprocessor (fallback): semantic chunk → per-chunk LLM extract
"""
from __future__ import annotations

import asyncio
import contextlib
import json
import logging
from collections.abc import Callable
from string import Template
from typing import Any

from strategy_forge.core.llm_client import LLMConnectionError
from strategy_forge.storage.graph_store import DeductionGraphStore

from ._utils import extract_json
from ._utils import extract_text as _extract_text
from .models import Ontology
from .preprocessor import DeductionPreprocessor

logger = logging.getLogger(__name__)


class ChunkExtractionCancelledError(Exception):
    """书籍摄入取消信号（_extract_from_chunks 在块间检查 cancel_event 抛出）。"""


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
  "relations": [{"source": "实体A", "target": "实体B", "relation": "关系名", "evidence": "原文证据", "strength": 0.8}]
}

## 规则
1. entity 字段的命名必须满足「重要约束」的要求（白名单模式下禁止新增白名单外实体；无限制模式下可自由命名但鼓励复用候选名）
2. 若发现别名，映射为标准名后再写入
3. 每个三元组需要 evidence（原文证据）
4. 仅提取本文本片段中实际出现的实体和关系——不要输出候选清单中在本文本内未出现的实体名
5. 如果以上实体类型无一匹配该实体的本质特征，type 字段请填 "_UNKNOWN"
6. relation 字段优先用体现「盟友/对手」极性的动词（结盟/同盟/安全承诺/合作/援助/支持 = 盟友向；对抗/制裁/封锁/遏制/战争/威胁/冲突 = 对手向），避免只写「签署协议」「影响」等无法判断敌友的中性词
7. strength 为关系强度（0-1：1=核心强绑定，如生死同盟/宣战；0.3=弱关联，如一般性贸易往来），可选字段，缺省按 1 处理

## 正确示例
文本片段："A国商务部将X科技等多家新兴市场科技企业列入贸易限制清单"
→ {"entities": [{"entity": "A国", "type": "国家", "description": "实施贸易限制的主权国家"}], "relations": [{"source": "A国", "target": "X科技", "relation": "制裁", "evidence": "将...列入清单", "strength": 0.9}]}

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
) -> dict[str, int]:
    """构建知识图谱。

    P1-3: 新增可选 entity_aliases（标准名 → 别名集合，来自预处理器的
    高频实体聚合），传入后抽取阶段会做别名归一（写库前经反向索引归一到
    标准名，保证同一实体不会因别名分裂成两个 ID），且 prompt 会注入真实
    的候选清单/别名映射而非"(无限制)"/"{}"。

    返回抽取统计 {entities, relations, chunks, failed, empty}——orchestrator
    阶段2 用它做产出预检（材料 substantial 而抽取过浅 → 快速失败并给出
    准确诊断，而不是带着残缺图谱走进阶段3 报误导性错误）。
    """
    from strategy_forge.core.llm_client import DeductionLLMClient as LLMClient
    from strategy_forge.core.providers import registry as _reg

    # P0 修复：重跑幂等——阶段 2 重跑（失败重试 / 早期取消后恢复重跑）时
    # 会话图库仍含上一次的实体/关系/事件，MERGE 只增不删：未再被抽取出的
    # 实体残留为僵尸节点（可被 Layer2 判 tier1 生成幽灵智能体）。会话图库
    # 为会话私有（graphs/<sid>/kuzu，书籍模式不走本函数），构建前整体清空；
    # 首次构建为空操作。
    try:
        _stale = graph.clear_session_data()
        if _stale > 0:
            log_fn("graph", f"检测到重跑：已清空上次图谱残留节点 {_stale} 个")
    except Exception as _ce:
        logger.warning("[GraphBuilder] 清空图谱残留数据失败（可能残留僵尸实体）: %s", _ce)

    client = LLMClient()

    entity_type_names, relation_type_names = ontology_type_lists(ontology)

    if preprocessor and preprocessor.result:
        result = preprocessor.result
        log_fn("graph", f"全量语义分块抽取: {len(result.chunks)} 个语义块")
        # P1: 章节坐标标注（preprocessor 已标注过则幂等跳过）
        from strategy_forge.core.chapter_index import annotate_chunks, parse_chapters
        chapters = parse_chapters(source)
        if chapters:
            annotate_chunks(list(result.chunks), chapters)
        return await _extract_from_chunks(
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
        # P1: 保留 ChunkResult 元数据（旧版只取 .content，source_pos/回目
        # 全部丢弃——溯源/证据视界无从建立）
        chunks = chunker.chunk(source)
        from strategy_forge.core.chapter_index import annotate_chunks, parse_chapters
        chapters = parse_chapters(source)
        if chapters:
            annotate_chunks(chunks, chapters)
        log_fn("graph", f"回退模式: {len(chunks)} 个语义块")
        return await _extract_from_chunks(
            client=client, chunks=chunks, graph=graph, log_fn=log_fn,
            entity_types=entity_type_names, relation_types=relation_type_names,
            entity_aliases=entity_aliases,
        )


def ontology_type_lists(ontology: Ontology | None) -> tuple[list[str], list[str]]:
    """ontology → (entity_types, relation_types)，含 _UNKNOWN 安全阀。

    P2-19: _UNKNOWN 缺则补（prompt 安全阀：无法归类的实体填 _UNKNOWN 而
    非硬套类型）。书籍摄入（book_ingest）与会话管线（build_graph）共用，
    保证同一本书两次摄入的类型空间一致。
    """
    entity_type_names = [e.name for e in ontology.entities] if ontology else [
        "Person", "Organization", "Event", "Concept", "Location"
    ]
    if "_UNKNOWN" not in entity_type_names:
        entity_type_names.append("_UNKNOWN")
    relation_type_names = [r.name for r in ontology.relations] if ontology else [
        "works_for", "involved_in", "located_in", "opposes", "supports"
    ]
    return entity_type_names, relation_type_names


def _chunk_meta(c: Any) -> dict[str, Any]:
    """块归一为元数据 dict（兼容纯字符串块——旧调用方/测试）。

    P1: 携带叙事时序坐标（chapter_index/chapter_title/source_pos），
    供溯源 sidecar 记录"实体/关系出自第几回"。
    """
    if isinstance(c, str):
        return {"content": c, "chapter_index": -1, "chapter_title": "",
                "source_pos": -1}
    try:
        ch = int(getattr(c, "chapter_index", -1))
    except (TypeError, ValueError):
        ch = -1
    try:
        sp = int(getattr(c, "source_pos", -1))
    except (TypeError, ValueError):
        sp = -1
    return {"content": getattr(c, "content", "") or "",
            "chapter_index": ch if ch >= 0 else -1,
            "chapter_title": str(getattr(c, "source_title", "") or ""),
            "source_pos": sp if sp >= 0 else -1}


def _record_prov(graph: Any, method: str, *args: Any, **kwargs: Any) -> None:
    """溯源记录的安全调用：graph 无该方法（测试替身/旧实现）时静默跳过。"""
    fn = getattr(graph, method, None)
    if callable(fn):
        try:
            fn(*args, **kwargs)
        except Exception as e:
            logger.debug("[Graph] 溯源记录失败（忽略）: %s", e)


async def _extract_from_chunks(
    client, chunks, graph, log_fn,
    entity_types, relation_types,
    entity_aliases: dict[str, Any] | None = None,
    resume_results: dict[int, tuple[list, list]] | None = None,
    on_result: Callable[[int, tuple[list, list, str]], None] | None = None,
    cancel_event: Any = None,
) -> dict[str, int]:
    """并发抽取 + 聚合写库。

    P2（书籍摄入断点续传）新增三个可选参数：
      - resume_results: {chunk_index: (entities, relations)} 已完成块结果
        （仅 kind="ok"），命中的块跳过 LLM 调用直接复用；
      - on_result: 每块抽取完成回调 (idx, (entities, relations, kind))，
        调用方据此持久化检查点（书籍摄入按块落盘 graph_ckpt.json）；
      - cancel_event: 取消信号——每块 LLM 调用前检查，置位后抛
        ChunkExtractionCancelled 并取消尚未完成的兄弟任务。

    异常语义修复：旧版 asyncio.gather 首异常即抛，但兄弟任务继续运行
    （LLM 断连时其余块仍在捶打已死服务）。现异常/取消时显式 cancel
    全部未完成任务并等待收尾，再向上抛。
    """
    from strategy_forge.core.config import config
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
    failed_chunks = 0       # LLM 调用失败（非连接错误，客户端内部已重试过）
    parse_failed_chunks = 0  # 拿到内容但 JSON 解析失败（截断/格式异常）
    empty_chunks = 0        # 解析成功但 0 实体 0 关系（可能是合法无博弈实体块）
    # P1: 块元数据（叙事时序坐标）——texts 与溯源共用
    metas = [_chunk_meta(c) for c in chunks]
    # 构建全文概览：从 chunks 多处采样
    texts = [m["content"] for m in metas]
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

    _cap = max(5000, config.deduction_chunk_size)

    async def _chunk_call(text: str) -> str | None:
        # P2: 取消检查——每块 LLM 调用前看一眼信号（书籍摄入取消响应）
        if cancel_event is not None and cancel_event.is_set():
            raise ChunkExtractionCancelledError()
        try:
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

    async def _extract_one(idx: int, text: str) -> tuple[list, list, str]:
        """单块：调用 + 解析。返回 (entities, relations, kind)。

        kind ∈ {"ok", "failed", "parse_failed", "empty"}：
          - failed:       LLM 调用失败（客户端内部已重试；temperature=0 确定性
                          解码下本层重试只会产出相同结果，故不重试）
          - parse_failed: 拿到内容但 JSON 解析失败（输出截断/格式异常——主内容
                          块丢失的头号嫌疑，旧版与合法空块一样被静默跳过）
          - empty:        解析成功但 0 实体 0 关系（可能是合法无博弈实体块）
          - ok:           正常抽出实体/关系
        调用方按 kind 聚合，并在阶段2产出预检中显式暴露，避免整块内容被静默
        丢弃后管线带着残缺图谱走到阶段3 报误导性的「0 个智能体」。
        """
        content = await _chunk_call(text)
        if not content:
            return [], [], "failed"
        try:
            data = extract_json(content)
        except Exception as e:
            logger.warning("[Graph] Chunk %d extract_json 异常: %s", idx, e)
            return [], [], "parse_failed"
        if data is None:
            logger.warning("[Graph] Chunk %d JSON 解析失败（输出截断或格式异常，len=%d）",
                           idx, len(content))
            return [], [], "parse_failed"
        entities, relations = _split_parsed(data)
        if not entities and not relations:
            return [], [], "empty"
        return entities, relations, "ok"

    # P2: 断点续传——resume_results 命中的块直接复用（书籍摄入按块落盘后
    # 重启/取消重试时跳过 LLM 调用）。仅 kind="ok" 结果入检查点，
    # failed/parse_failed/empty 块在续传时重跑（期望得到更好结果）。
    results: list[tuple[list, list, str] | None] = [None] * len(texts)
    pending_idx: list[int] = []
    for i in range(len(texts)):
        if resume_results and i in resume_results:
            ents, rels = resume_results[i]
            results[i] = (ents, rels, "ok" if (ents or rels) else "empty")
        else:
            pending_idx.append(i)
    if resume_results and pending_idx:
        log_fn("graph",
               f"  检查点续传: {len(texts) - len(pending_idx)}/{len(texts)} 块复用已抽结果")

    async def _tracked(i: int) -> None:
        r = await _extract_one(i, texts[i])
        results[i] = r
        if on_result is not None:
            # 回调异常（如取消信号）向上传播，由 gather 守卫统一收尾
            on_result(i, r)

    if pending_idx:
        tasks = [asyncio.create_task(_tracked(i)) for i in pending_idx]
        try:
            await asyncio.gather(*tasks)
        except BaseException:
            # 修复：首异常（取消/连接错误）时取消全部未完成兄弟任务并等待
            # 收尾——旧版 gather 直接抛，孤儿任务继续运行（LLM 断连时其余
            # 块仍在捶打已死服务，且其异常无人检索）。
            for t in tasks:
                t.cancel()
            with contextlib.suppress(BaseException):
                await asyncio.gather(*tasks, return_exceptions=True)
            raise

    # 先聚合再写库：多块抽取对同一实体会给出多条描述，它们是互补 facet 而非
    # 纠正。旧版逐块 upsert_entity 直接写库（后写覆盖），高频实体先出现的丰富
    # 描述会被后一块的一句短描述覆盖（如《大国博弈》中国 12 次提及只剩最后一
    # 句静态贸易描述），导致 L2 分级误判、人设生成单薄。现先按实体 ID 聚合
    # 「信息量最大的描述」再统一写库，保证累积不丢信息。
    best_entities: dict[str, dict] = {}   # ent_id → {name, type, description}
    pending_relations: list[tuple] = []  # (sid, tid, relation, evidence, meta)

    for i, (entities, relations, kind) in enumerate(results):
        if kind == "failed":
            failed_chunks += 1
            continue
        if kind == "parse_failed":
            parse_failed_chunks += 1
            continue
        if kind == "empty":
            empty_chunks += 1
            log_fn("graph", f"  块 {i+1}/{len(chunks)}: 0 实体（无博弈实体）")
            continue
        # kind == "ok"：聚合实体（保留最长描述 / 非空类型），暂不写库
        meta = metas[i] if i < len(metas) else _chunk_meta("")
        for ent in entities:
            # P1-3: 写库前别名归一——同一实体的不同写法（如"华府"/"美国"）
            # 经反向索引归一到标准名，避免分裂成两个实体 ID。
            name = rev_alias.get(ent.get("entity", ""), ent.get("entity", ""))
            ent_id = _make_id(name, "")
            desc = ent.get("description", "") or ""
            etype = ent.get("type", "") or ""
            total_entities += 1
            cur = best_entities.get(ent_id)
            if cur is None:
                best_entities[ent_id] = {"name": name, "type": etype, "description": desc}
            else:
                if len(desc) > len(cur["description"]):
                    cur["description"] = desc
                if etype and not cur["type"]:
                    cur["type"] = etype
            # P1: 溯源——实体首现坐标 + 逐章描述切面（证据视界的基础：
            # T0 分支推演只取 chapter ≤ T0 的描述，杜绝未来知识泄漏）
            _record_prov(graph, "record_entity_provenance", ent_id,
                         chapter_index=meta["chapter_index"],
                         chapter_title=meta["chapter_title"],
                         first_pos=meta["source_pos"], description=desc)
        for rel in relations:
            # 关系端点同样归一，防止"华府→美国"与"美国→华盛顿"端点分裂
            sname = rev_alias.get(rel.get("source", ""), rel.get("source", ""))
            tname = rev_alias.get(rel.get("target", ""), rel.get("target", ""))
            # 关系强度（prompt 可选字段）：缺省/非法值回退 1.0，限幅防越界
            try:
                _w = max(0.1, min(2.0, float(rel.get("strength", 1.0))))
            except (TypeError, ValueError):
                _w = 1.0
            pending_relations.append((_make_id(sname, ""), _make_id(tname, ""),
                                      rel.get("relation", ""), rel.get("evidence", ""),
                                      meta, _w))
            total_relations += 1
        _report = f"  块 {i+1}/{len(chunks)}: {len(entities)} 实体, {len(relations)} 关系"
        if relations:
            _sample = [r.get("relation","?") for r in relations[:5]]
            _report += f" | 关系采样: {_sample}"
        log_fn("graph", _report)

    # 统一写库：先实体（upsert_relation 校验端点存在性，实体必须先注册），后关系。
    for ent_id, info in best_entities.items():
        graph.upsert_entity(ent_id, info["name"], info["type"], info["description"])
    lost_relations = 0
    for sid, tid, rel, ev, meta, weight in pending_relations:
        # P1-3 收尾：端点缺失的悬空关系统计进 stats（旧版忽略返回值，
        # 只有逐条 warning，图谱残缺规模不可见）
        if not graph.upsert_relation(sid, tid, rel, weight=weight, evidence=ev):
            lost_relations += 1
        # P1: 关系溯源（出自第几回）——证据视界过滤关系边用
        _record_prov(graph, "record_relation_provenance", sid, tid, rel,
                     chapter_index=meta["chapter_index"],
                     first_pos=meta["source_pos"])
    if lost_relations:
        log_fn("graph", f"⚠️ {lost_relations} 条关系因端点缺失被跳过（详见 warning），图谱可能残缺")

    # 抽取失败显性化：有块被丢弃时 prominent 提示（旧版仅单行 warning，
    # 主内容块被丢弃时图谱残缺/过浅，管线却照常推进）
    if failed_chunks or parse_failed_chunks:
        log_fn("graph", f"⚠️ 抽取异常: {failed_chunks} 块调用失败 + "
                        f"{parse_failed_chunks} 块解析失败 / 共 {len(texts)} 块，"
                        f"实体覆盖不完整")
    stats = {"entities": total_entities, "relations": total_relations,
             "chunks": len(texts), "lost_relations": lost_relations,
             "failed": failed_chunks + parse_failed_chunks,
             "parse_failed": parse_failed_chunks,
             "empty": empty_chunks}
    logger.info("[Graph] 抽取统计: %s", stats)
    return stats


def _build_reverse_alias(alias_map: dict[str, set[str]]) -> dict[str, str]:
    """Build O(1) reverse lookup: alias → standardized name."""
    rev: dict[str, str] = {}
    for std_name, aliases in alias_map.items():
        rev[std_name] = std_name
        for a in aliases:
            rev[a] = std_name
    return rev


def _split_parsed(data: Any) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """把 extract_json 成功解析的结果拆成 (entities, relations)。

    兼容两种结构：{"entities": [...], "relations": [...]} 对象，或三元组
    数组（含 "entity" 键归 entities，含 "source" 键归 relations）。
    """
    entities: list[dict[str, Any]] = []
    relations: list[dict[str, Any]] = []
    if isinstance(data, dict):
        entities = data.get("entities", []) or []
        relations = data.get("relations", []) or []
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


def _parse_extraction(raw: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    data = extract_json(raw)
    if data is None:
        logger.warning("[Graph] extract_json returned None for raw (len=%d): %.200s", len(raw), raw[:200])
        return [], []
    return _split_parsed(data)


def _make_id(name: str, etype: str) -> str:
    import hashlib
    raw = f"{name}:{etype}".encode()
    return hashlib.md5(raw).hexdigest()[:12]
