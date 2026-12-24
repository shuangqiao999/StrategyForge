"""Deduction Engine Preprocessor — semantic chunking + LanceDB indexing + hybrid retrieval.

Embedding calls use synchronous HTTP (requests); LLM entity discovery uses async.
"""
from __future__ import annotations

import contextlib
import logging
import os
import re
import threading
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import requests

logger = logging.getLogger(__name__)


@dataclass
class PreprocessResult:
    session_id: str
    chunks: list[Any]
    high_freq_entities: dict[str, set[str]]
    low_freq_entities: dict[str, set[str]]
    entity_aliases: dict[str, set[str]] = field(default_factory=dict)
    total_chunks: int = 0
    total_entities: int = 0
    entity_frequencies: dict[str, int] = field(default_factory=dict)
    entity_chunk_coverage: dict[str, int] = field(default_factory=dict)
    # P1: 章节索引（[{index,title,number,start,end}]；无章节结构为 []）
    chapters: list[dict[str, Any]] = field(default_factory=list)


class DeductionPreprocessor:
    def __init__(self, workspace_root: str | Path, session_id: str,
                 table_name: str | None = None) -> None:

        ws = Path(workspace_root)
        self.workspace_root = ws
        self.session_id = session_id
        # P2: 书籍摄入用独立表名（book_chunks_<bid>，跨会话共享）；
        # 会话默认 deduction_chunks_<sid>（会话私有，随会话删除清理）
        self.table_name = table_name or f"deduction_chunks_{session_id}"
        # 嵌入文本前缀长度：默认跟随 chunk_size（覆盖整块）；可用 FORGE_INDEX_PREFIX_LEN 显式覆盖。
        # 注意：前缀需适配嵌入模型上下文窗口——大上下文模型（如 qwen3-embedding）可覆盖整块。
        from strategy_forge.core.providers import registry as _reg
        self._INDEX_PREFIX_LEN = int(os.getenv("FORGE_INDEX_PREFIX_LEN", "") or _reg.chunk_size)
        # 召回时按实体名定位的片段宽度（决策期每片段带回的字符数）。
        self._recall_snippet_chars = int(os.getenv("FORGE_RECALL_SNIPPET_CHARS", "600"))

        self._db: Any = None
        self._table: Any = None
        self._event_table: Any = None
        self._event_table_name: str = ""
        self._dim: int = 0
        self._result: PreprocessResult | None = None
        # P1: 当前 chunk 表是否带叙事时序坐标列（旧表兼容开关）
        self._table_has_coords: bool = False
        # P3: 证据视界——分支点 T0 的章节边界（chapter_index ≤ 此值才可见）。
        # None=无视界（全文可见）；由 orchestrator 解析 branch_point 后设置。
        self._evidence_horizon: int | None = None

        # 检索加速缓存：chunks 表 preprocess 后不可变 + agent 名/查询高度重复，
        # 故缓存"查询文本→向量"与"实体召回结果"，在优化器 M×N 并发共享同一
        # preprocessor 时把重复嵌入/检索降到近零，避免压垮本地嵌入服务。
        self._cache_lock = threading.Lock()
        self._embed_cache: dict[str, list[float]] = {}
        self._recall_cache: dict[tuple, list[str]] = {}
        self._dynamic_cache: dict[tuple, list[str]] = {}
        self._fts_ready: bool = False
        self._event_fts_ready: bool = False
        self._event_fts_dirty: bool = False
        self._progress_cb: Any = None

        self.embed_cache_hits: int = 0
        self.recall_cache_hits: int = 0
        # P2-10: 事件嵌入失败计数——旧版仅 logger.debug 后静默 return，
        # 嵌入服务故障时整个会话的动态事件记忆无声缺失且无迹可查。
        self.event_embed_failures: int = 0

        self._embed_config = self._resolve_embed_config()
        self._embed_url = self._resolve_embed_url()
        self._embed_model = self._resolve_embed_model()
        self._http = requests.Session()
        self._http.headers["Content-Type"] = "application/json"
        api_key = self._embed_config.get("api_key", "") or ""
        if api_key:
            self._http.headers["Authorization"] = f"Bearer {api_key}"

        self._init_lancedb()

    def _resolve_embed_config(self) -> dict:
        """Resolve embedding config via the unified provider registry."""
        try:
            from strategy_forge.core.providers import registry
            return registry.resolve_for_embedding()
        except Exception as e:
            logger.warning("[Preprocessor] Failed to read embedding config: %s", e)
            return {}

    def _resolve_embed_url(self) -> str:
        base = self._embed_config.get("api_base", "") or ""
        if base:
            return base.rstrip("/") + "/embeddings"
        logger.warning("[Preprocessor] No embedding_api_base configured — "
                       "LanceDB indexing will be skipped")
        return ""

    def _resolve_embed_model(self) -> str:
        return self._embed_config.get("model_name", "") or ""

    def _init_lancedb(self) -> None:
        import lancedb

        from strategy_forge.core.config import config
        lance_dir = str(config.deduction_data_dir / "lancedb")
        Path(lance_dir).mkdir(parents=True, exist_ok=True)
        self._db = lancedb.connect(lance_dir)

    def _create_or_open(self, name: str, schema: Any) -> Any:
        """健壮地获取一张 LanceDB 表：存在则打开，不存在则创建。

        防止重跑/上次崩溃残留导致 table_names() 未列出但 create(mode="create")
        又报 'already exists' 的冲突：create 失败时回退 open；open 再失败则覆盖重建。
        """
        try:
            if name in self._db.table_names():
                return self._db.open_table(name)
        except Exception as e:
            logger.debug("[Preprocessor] table_names/open probe failed for %s: %s", name, e)
        try:
            return self._db.create_table(name, schema=schema, mode="create")
        except Exception as e:
            logger.warning("[Preprocessor] create '%s' failed (%s); 尝试打开已存在表", name, e)
            try:
                return self._db.open_table(name)
            except Exception as e2:
                logger.warning("[Preprocessor] open '%s' 也失败 (%s)，覆盖重建", name, e2)
                return self._db.create_table(name, schema=schema, mode="overwrite")

    def _ensure_table(self, dim: int) -> None:
        if self._table is not None:
            return
        import pyarrow as pa
        # P1: 叙事时序坐标列（chunk_index/source_pos/chapter_index/chapter_title）。
        # 旧表（无坐标列）经 _create_or_open 打开后 _table_has_coords=False，
        # 写入回退旧 schema——LanceDB 无 ALTER ADD COLUMN，只能双 schema 兼容。
        schema = pa.schema([
            pa.field("id", pa.string()),
            pa.field("vector", pa.list_(pa.float32(), dim)),
            pa.field("content", pa.string()),
            pa.field("session_id", pa.string()),
            pa.field("chunk_index", pa.int64()),
            pa.field("source_pos", pa.int64()),
            pa.field("chapter_index", pa.int64()),
            pa.field("chapter_title", pa.string()),
        ])
        self._table = self._create_or_open(self.table_name, schema)
        try:
            names = set(self._table.schema.names)
        except Exception:
            names = set()
        self._table_has_coords = "chapter_index" in names

    def _ensure_event_table(self, dim: int) -> None:
        if self._event_table is not None:
            return
        import pyarrow as pa
        schema = pa.schema([
            pa.field("event_id", pa.string()),
            pa.field("vector", pa.list_(pa.float32(), dim)),
            pa.field("content", pa.string()),
            pa.field("agent_id", pa.string()),
            pa.field("round_number", pa.int32()),
            pa.field("session_id", pa.string()),
            pa.field("priority", pa.float32()),
            pa.field("event_type", pa.string()),
            pa.field("visibility", pa.string()),
            pa.field("participants", pa.string()),
        ])
        self._event_table_name = f"deduction_events_{self.session_id}"
        self._event_table = self._create_or_open(self._event_table_name, schema)

    # ── P2: 书籍资产模式（chunk 表挂载，不重建索引） ──

    def set_result(self, result: PreprocessResult) -> None:
        """注入重建的预处理结果（书籍模式：结果在书籍摄入时构建并持久化，
        会话物化时从 meta.json 重建，供注册中心/报告器使用）。"""
        self._result = result

    def set_evidence_horizon(self, boundary_chapter: int) -> None:
        """P3: 设置证据视界——retrieve_for_entity 只返回该章节（含）之前的块。

        反事实推演的 T0 语义：智能体只能"知道"分支点之前的历史。
        - boundary_chapter 为章节索引（0 起）；未标注坐标的块（chapter_index=-1/NULL）
          保守保留（无法判定是否未来内容）；
        - 旧表无坐标列时 _table_has_coords=False，视界不生效（调用方降级告警）；
        - 设置后清空静态召回缓存（缓存键含视界，清空双保险）。
        须在任何 retrieve_for_entity 调用前设置。
        """
        self._evidence_horizon = int(boundary_chapter)
        with self._cache_lock:
            self._recall_cache.clear()

    def attach_chunk_table(self, table_name: str) -> bool:
        """挂载已存在的 chunk 表（书籍摄入产物 book_chunks_<bid>）做检索。

        书籍会话不重跑 preprocess——chunk 向量/FTS 索引在摄入时已建好，
        所有引用该书的会话共享同一张表（只读）。挂载后 retrieve_for_entity
        等检索路径照常工作；事件表按需初始化（会话私有，写入不污染书籍资产）。
        表不存在/打开失败返回 False（调用方降级为无原文召回）。
        """
        if self._db is None:
            return False
        try:
            if table_name not in self._db.table_names():
                return False
            table = self._db.open_table(table_name)
        except Exception as e:
            logger.warning("[Preprocessor] attach_chunk_table 失败 (%s): %s",
                           table_name, e)
            return False
        self._table = table
        # 向量维度（检索阈值/嵌入缓存依赖 _dim > 0）
        try:
            for f in table.schema:
                if f.name == "vector":
                    self._dim = int(f.type.list_size)
                    break
        except Exception:
            pass
        try:
            names = set(table.schema.names)
        except Exception:
            names = set()
        self._table_has_coords = "chapter_index" in names
        # FTS 索引存在性精确探测：仅当真有 FTS 索引才启用混合检索。
        # （vector IVF 索引也在 list_indices 里，误判会让 hybrid 查询
        # 抛异常→整实体召回静默归零，比纯向量更糟。）
        self._fts_ready = False
        try:
            for ix in table.list_indices():
                if str(getattr(ix, "index_type", "")).upper() == "FTS":
                    self._fts_ready = True
                    break
        except Exception:
            pass
        # 事件表（会话私有）按需初始化——simulator/reporter 写入依赖它
        if self._dim > 0:
            try:
                self._ensure_event_table(self._dim)
            except Exception as e:
                logger.warning("[Preprocessor] 事件表初始化失败: %s", e)
        logger.info("[Preprocessor] 已挂载书籍 chunk 表 %s (dim=%d, fts=%s)",
                    table_name, self._dim, self._fts_ready)
        return True

    def drop_table(self, name: str) -> None:
        """删除指定表（书籍摄入续传保护：写入中途崩溃的残留表重建前清掉）。"""
        if self._db is None:
            return
        try:
            if name in self._db.table_names():
                self._db.drop_table(name)
                logger.info("[Preprocessor] Dropped table: %s", name)
        except Exception as e:
            logger.warning("[Preprocessor] Failed to drop %s: %s", name, e)

    def table_row_count(self, name: str) -> int:
        """表行数（书籍摄入幂等判断：表存在且有行才算索引完成）。"""
        if self._db is None:
            return 0
        try:
            if name not in self._db.table_names():
                return 0
            return int(self._db.open_table(name).count_rows())
        except Exception:
            return 0

    # ── Sync Embedding (no asyncio) ──

    def _sync_embed_single(self, text: str) -> list[float]:
        key = text[:self._INDEX_PREFIX_LEN]
        with self._cache_lock:
            cached = self._embed_cache.get(key)
            if cached is not None:
                self.embed_cache_hits += 1
                return cached
        r = self._http.post(self._embed_url, json={
            "input": key,
            "model": self._embed_model,
        }, timeout=60)
        r.raise_for_status()
        vec = r.json()["data"][0]["embedding"]
        with self._cache_lock:
            self._embed_cache[key] = vec
        return vec

    def _sync_embed_batch(self, texts: list[str]) -> list[list[float]]:
        r = self._http.post(self._embed_url, json={
            "input": [t[:self._INDEX_PREFIX_LEN] for t in texts],
            "model": self._embed_model,
        }, timeout=120)
        r.raise_for_status()
        return [d["embedding"] for d in r.json()["data"]]

    def _auto_detect_dim(self) -> int:
        try:
            vec = self._sync_embed_single("dimension auto-detect probe")
            if vec and len(vec) > 0:
                logger.info("[Preprocessor] Auto-detected embedding dimension: %d", len(vec))
                return len(vec)
        except Exception as e:
            logger.warning("[Preprocessor] Dimension probe failed: %s", e)
        return 0

    # ── Dynamic event memory ──

    def add_event_memory(self, content: str, agent_id: str,
                         round_number: int, event_type: str = "",
                         priority: float = 0.5,
                         visibility: str = "public",
                         participants: str = "") -> None:
        if self._event_table is None or self._dim <= 0:
            return
        embed_text = f"[R{round_number}] {event_type}: {content}"[:self._INDEX_PREFIX_LEN]
        try:
            vec = self._sync_embed_single(embed_text)
        except Exception as e:
            # P2-10: 计数 + 前几次/周期性 warning（不再仅 debug 级静默）。
            # 事件写入失败意味着该轮信息对后续决策不可见——必须可观测。
            self.event_embed_failures += 1
            n = self.event_embed_failures
            if n <= 3 or n % 50 == 0:
                logger.warning("[Preprocessor] add_event_memory embed failed (#%d): %s", n, e)
            return
        try:
            self._event_table.add([{
                "event_id": str(uuid.uuid4()),
                "vector": vec, "content": content,
                "agent_id": agent_id, "round_number": round_number,
                "session_id": self.session_id,
                "priority": priority, "event_type": event_type,
                "visibility": visibility or "public",
                "participants": participants or "",
            }])
        except Exception:
            try:
                # Fallback for tables without visibility/participants columns
                self._event_table.add([{
                    "event_id": str(uuid.uuid4()),
                    "vector": vec, "content": content,
                    "agent_id": agent_id, "round_number": round_number,
                    "session_id": self.session_id,
                    "priority": priority, "event_type": event_type,
                }])
            except Exception:
                # Fallback for old tables without priority/event_type columns
                self._event_table.add([{
                    "event_id": str(uuid.uuid4()),
                    "vector": vec, "content": content,
                    "agent_id": agent_id, "round_number": round_number,
                    "session_id": self.session_id,
                }])
        # 事件表已变更，标记 FTS 索引需在下次检索前重建（每轮至多一次）
        self._event_fts_dirty = True

    def retrieve_latest_intervention(self) -> dict | None:
        """检索最近的一条用户干预或不可变目标指令。

        兼容接口：内部走 retrieve_directives(limit=1)。多条指令场景
        （反事实假设 + 推演前目标 + 导演提示并存）请用 retrieve_directives。
        """
        directives = self.retrieve_directives(limit=1)
        return directives[0] if directives else None

    def retrieve_directives(self, limit: int = 3) -> list[dict]:
        """检索按优先级排序的前 N 条外部指令（干预/不可变目标/导演提示）。

        锚点链路修复：旧版只返回最高优先级一条——反事实假设（priority 0.95）
        在场时会遮蔽推演前目标（0.9）与导演提示（0.95），决策 prompt 的
        「外部指令」槽位丢失锚点信息。现按 (-priority, -round_number) 排序、
        内容去重后返回至多 limit 条。

        优先用 LanceDB 的 .where() 过滤下推（避免整表 to_arrow 扫描）；
        不支持时回退全表扫描。
        """
        if self._event_table is None:
            return []
        where_clause = ("priority >= 0.9 OR "
                        "event_type IN ('user_intervention', 'immutable_goal')")
        items: list[dict] = []
        try:
            rows = self._event_table.search().where(where_clause).limit(100).to_list()
            items = [{
                "content": r.get("content", ""),
                "round_number": r.get("round_number", 0) or 0,
                "priority": r.get("priority", 0.0) or 0.0,
            } for r in rows]
        except Exception:
            items = self._scan_directives()
        items.sort(key=lambda x: (-x["priority"], -x["round_number"]))
        out: list[dict] = []
        seen: set[str] = set()
        for it in items:
            content = str(it.get("content", "") or "").strip()
            if not content or content in seen:
                continue
            seen.add(content)
            out.append(it)
            if len(out) >= max(1, int(limit)):
                break
        return out

    def _scan_directives(self) -> list[dict]:
        """回退路径：全表扫描筛选干预/目标（兼容不支持 where 的环境）。"""
        try:
            raw = self._event_table.to_arrow().to_pydict()
            has_priority = "priority" in raw
            has_etype = "event_type" in raw
            items = []
            for i in range(len(raw["event_id"])):
                p = raw.get("priority", [0])[i] if has_priority else 0
                et = raw.get("event_type", [""])[i] if has_etype else ""
                if p >= 0.9 or et in ("user_intervention", "immutable_goal"):
                    items.append({
                        "content": raw["content"][i],
                        "round_number": raw["round_number"][i],
                        "priority": p,
                    })
            return items
        except Exception:
            return []

    _EVENT_EXCLUDED_TYPES = frozenset({"immutable_goal", "user_intervention"})

    def _ensure_event_fts(self) -> None:
        """按需为动态事件表建/重建 content 全文索引（混合检索用）。

        事件增量写入后置 _event_fts_dirty；此处每轮至多重建一次，控制开销。
        原生 FTS（lancedb 0.33，无需 tantivy）；失败则保持纯向量检索。
        """
        if self._event_table is None:
            return
        if self._event_fts_ready and not self._event_fts_dirty:
            return
        try:
            self._event_table.create_fts_index("content", replace=True)
            self._event_fts_ready = True
            self._event_fts_dirty = False
            logger.debug("[Preprocessor] Rebuilt event FTS index (hybrid enabled)")
        except Exception as e:
            self._event_fts_ready = False
            logger.debug("[Preprocessor] event FTS skipped (vector-only): %s", e)

    def retrieve_dynamic_events(
        self, query_text: str, top_k: int = 3, min_similarity: float = 0.4,
        observer: str = "",
    ) -> list[str]:
        """检索动态事件记忆。

        observer 非空时启用可见性过滤：visibility=private 的事件仅当
        observer（名称或实体ID）出现在 participants 或为事件行动者时可见。
        observer 为空 = 上帝视角（报告器/裁判使用），可见全部事件。
        """
        if self._event_table is None or self._dim <= 0:
            return []
        from strategy_forge.core.providers import registry as _reg
        use_hybrid = _reg.event_hybrid
        cache_key = (query_text[:80], top_k, min_similarity, use_hybrid, observer)
        cached = self._dynamic_cache.get(cache_key)
        if cached is not None:
            return cached
        try:
            query_vec = self._sync_embed_single(query_text)
        except Exception:
            return []
        if use_hybrid:
            self._ensure_event_fts()
        hybrid = use_hybrid and self._event_fts_ready and bool(query_text)
        fetch_k = top_k * 3
        where_clause = "event_type NOT IN ('immutable_goal', 'user_intervention')"
        try:
            if hybrid:
                q = (self._event_table.search(query_type="hybrid")
                     .vector(query_vec).text(query_text))
            else:
                q = self._event_table.search(query_vec).metric("cosine")
            with contextlib.suppress(Exception):
                q = q.where(where_clause)
            raw = q.limit(fetch_k).to_list()
        except Exception:
            # 混合检索若因索引/版本异常失败，兜底回退纯向量
            if hybrid:
                try:
                    raw = (self._event_table.search(query_vec).metric("cosine")
                           .limit(fetch_k).to_list())
                    hybrid = False
                except Exception:
                    return []
            else:
                return []
        if not raw:
            return []
        min_distance = 1.0 - min_similarity
        results: list[str] = []
        for r in raw:
            # Python 侧强制剔除目标/干预事件，保证即使 hybrid 的 where 未生效也不泄漏
            if r.get("event_type", "") in self._EVENT_EXCLUDED_TYPES:
                continue
            # 可见性过滤：私密事件只有参与者可见（信息差是博弈资源）
            # P2-9: participants 为 "|" 连接的名单（simulator 写入格式），
            # 必须按分隔符拆分后精确比对——旧版子串匹配让 observer="美国"
            # 误中 participant="美国国防部"，私密事件越权泄漏。
            if observer and (r.get("visibility", "") or "public") == "private":
                parts = {p.strip() for p in (r.get("participants", "") or "").split("|")
                         if p.strip()}
                if observer not in parts and observer != (r.get("agent_id", "") or ""):
                    continue
            # hybrid: 靠 RRF 融合排序 + top_k 截断，不套用余弦阈值；
            # 纯向量: 沿用 _distance 相似度门槛过滤。
            if not hybrid and r.get("_distance", 10.0) >= min_distance:
                continue
            content = r.get("content", "")
            if content and content not in results:
                results.append(content[:600])
            if len(results) >= top_k:
                break
        self._dynamic_cache[cache_key] = results
        return results

    def clear_round_cache(self) -> None:
        self._dynamic_cache.clear()
    def retrieve_for_entity(
        self, entity_name: str, top_k: int = 5,
        must_contain: set[str] | None = None,
    ) -> list[str]:
        if self._table is None or self._dim <= 0:
            return []
        # P3: 证据视界生效需表带坐标列（旧表无坐标 → 无视界，召回不降级）
        horizon = self._evidence_horizon if self._table_has_coords else None
        cache_key = (entity_name, top_k,
                     frozenset(must_contain) if must_contain else None, horizon)
        with self._cache_lock:
            cached = self._recall_cache.get(cache_key)
            if cached is not None:
                self.recall_cache_hits += 1
                return list(cached)
        try:
            query_vec = self._sync_embed_single(entity_name)
        except Exception:
            return []
        # P3: 证据视界下推——LanceDB 标量过滤在存储层排除 T0 之后的块；
        # 有视界时加大取回宽度（过滤后仍需凑满 top_k）。双保险：即便 where
        # 未生效，下方 Python 侧仍强制剔除未来块。
        where = (f"chapter_index < 0 OR chapter_index <= {horizon}"
                 if horizon is not None else None)
        fetch_k = top_k * (6 if horizon is not None else 3)
        try:
            raw = self._hybrid_or_vector_search(self._table, query_vec, entity_name,
                                                fetch_k, where=where)
        except Exception:
            if where is None:
                return []
            # where 下推不被支持（旧版 LanceDB/特殊索引组合）→ 降级纯检索 + Python 后过滤
            try:
                raw = self._hybrid_or_vector_search(self._table, query_vec, entity_name,
                                                    fetch_k, where=None)
            except Exception:
                return []
        results: list[str] = []
        seen: set[str] = set()
        for r in raw:
            content = r.get("content", "")
            if not content or content in seen:
                continue
            if horizon is not None:
                ci = r.get("chapter_index")
                try:
                    ci = int(ci) if ci is not None else -1
                except (TypeError, ValueError):
                    ci = -1
                if ci > horizon:
                    continue  # 未来块——证据视界外（where 未生效时的强制兜底）
            if must_contain and not any(kw in content for kw in must_contain):
                continue
            seen.add(content)
            results.append(self._snippet_around(content, entity_name, self._recall_snippet_chars))
            if len(results) >= top_k:
                break
        with self._cache_lock:
            self._recall_cache[cache_key] = list(results)
        return results

    def retrieve_for_report(self, query_text: str, top_k: int = 8) -> list[str]:
        """P4: 报告/分析专用检索——不应用证据视界。

        证据视界约束的是推演智能体（不得知道未来）；而报告的"分析师"
        需要看到 T0 之后的原史才能构建正典基线（canon baseline）。本方法
        只允许 reporter/causal_analyst 调用，绝不能接入智能体决策路径。
        检索语义同 retrieve_for_entity（hybrid/向量），但返回整块内容
        （800 字截断）而非实体片段——分析师需要叙事上下文。
        """
        if self._table is None or self._dim <= 0 or not query_text:
            return []
        cache_key = ("__report__", query_text[:120], top_k)
        with self._cache_lock:
            cached = self._recall_cache.get(cache_key)
            if cached is not None:
                return list(cached)
        try:
            query_vec = self._sync_embed_single(query_text[:200])
        except Exception:
            return []
        try:
            raw = self._hybrid_or_vector_search(
                self._table, query_vec, query_text[:120], top_k * 3)
        except Exception:
            return []
        results: list[str] = []
        seen: set[str] = set()
        for r in raw:
            content = (r.get("content", "") or "").strip()
            if not content or content in seen:
                continue
            seen.add(content)
            results.append(content[:800])
            if len(results) >= top_k:
                break
        with self._cache_lock:
            self._recall_cache[cache_key] = list(results)
        return results

    def _snippet_around(self, content: str, name: str, width: int) -> str:
        """返回实体名附近的一段文本（width 字，实体名位于前 1/3 处）；找不到则取开头。"""
        idx = content.find(name)
        if idx < 0:
            return content[:width]
        start = max(0, idx - width // 3)
        return content[start:start + width]

    def _hybrid_or_vector_search(self, table, query_vec, query_text, fetch_k,
                                 where: str | None = None):
        if self._fts_ready and query_text:
            q = table.search(query_type="hybrid").vector(query_vec).text(query_text)
        else:
            q = table.search(query_vec).metric("cosine")
        if where:
            # P3: 证据视界标量下推（chapter_index 过滤在存储层完成）
            q = q.where(where)
        return q.limit(fetch_k).to_list()

    # ── Main preprocessing pipeline ──

    @property
    def result(self) -> PreprocessResult | None:
        return self._result

    async def preprocess(self, source: str) -> PreprocessResult:
        from strategy_forge.core.chunker import TextChunker
        from strategy_forge.core.providers import registry as _reg
        from strategy_forge.core.tokenizer import extract_named_entities

        # 1. semantic chunking
        _cs = max(256, _reg.chunk_size)
        chunker = TextChunker(strategy="paragraph", max_chunk_size=_cs)
        chunks = chunker.chunk(source, file_type=".txt")
        # P1: 叙事时序坐标——章节索引解析 + 块级章节标注（chunk.source_pos
        # 已由 chunker 标注）。无章节结构的文本 chapters=[]，全链路降级无感。
        from strategy_forge.core.chapter_index import annotate_chunks, parse_chapters
        chapters = parse_chapters(source)
        if chapters:
            annotate_chunks(chunks, chapters)
        chapters_json = [ch.to_dict() for ch in chapters]
        chunk_texts = [c.content for c in chunks]
        logger.info("[Preprocessor] Chunked into %d semantic chunks (chapters=%d)",
                    len(chunks), len(chapters))

        # 2. Jieba POS entity extraction
        all_entities = extract_named_entities(source, top_k=1000, min_freq=1)
        high_freq: dict[str, set[str]] = {}
        low_freq: dict[str, set[str]] = {}
        entity_freq: dict[str, int] = {}
        entity_chunk_cov: dict[str, int] = {}
        for std_name, aliases in all_entities.items():
            count = len(re.findall(re.escape(std_name), source))
            for alias in aliases:
                # P2-8: 双向排除子串重叠——alias ⊂ std_name 与 std_name ⊂ alias
                # 都会与 std_name 的 findall 重复计数（如 std="美国"、
                # alias="美国国防部"：后者的每次出现都已含"美国"）。
                if alias != std_name and alias not in std_name and std_name not in alias:
                    count += len(re.findall(re.escape(alias), source))
            entity_freq[std_name] = count
            entity_chunk_cov[std_name] = sum(
                1 for ct in chunk_texts
                if std_name in ct or any(a in ct for a in aliases))
            if count >= 2:
                high_freq[std_name] = aliases
            else:
                low_freq[std_name] = aliases
        logger.info("[Preprocessor] Entities (jieba): %d total, %d high-freq, %d low-freq",
                    len(all_entities), len(high_freq), len(low_freq))

        # 3. LanceDB vector indexing
        dim = self._auto_detect_dim()
        self._dim = dim
        if dim <= 0:
            logger.warning("[Preprocessor] Dimension is 0, skipping LanceDB indexing")
            self._result = PreprocessResult(
                session_id=self.session_id, chunks=list(chunks),
                high_freq_entities=high_freq, low_freq_entities=low_freq,
                # P2-7: 与另两条返回路径对齐——旧版漏传 entity_aliases，
                # 嵌入服务故障时下游（entity_registry 词典加载/graph_builder
                # 别名归一）拿到空字典，实体治理降级为无别名模式。
                entity_aliases=all_entities,
                total_chunks=len(chunks), total_entities=len(all_entities),
                entity_frequencies=entity_freq, entity_chunk_coverage=entity_chunk_cov,
                chapters=chapters_json)
            return self._result

        self._ensure_table(dim)
        self._ensure_event_table(dim)

        chunk_ids = [f"chunk-{uuid.uuid4().hex[:8]}" for _ in chunks]
        chunk_prefixes = [c.content[:self._INDEX_PREFIX_LEN] for c in chunks]
        try:
            vecs = self._sync_embed_batch(chunk_prefixes)
        except Exception as e:
            logger.warning("[Preprocessor] Batch embed failed: %s", e)
            self._result = PreprocessResult(
                session_id=self.session_id, chunks=list(chunks),
                high_freq_entities=high_freq, low_freq_entities=low_freq,
                entity_aliases=all_entities,
                total_chunks=len(chunks), total_entities=len(all_entities),
                entity_frequencies=entity_freq, entity_chunk_coverage=entity_chunk_cov,
                chapters=chapters_json)
            return self._result

        # P1: 行携带叙事时序坐标（旧表无坐标列时回退旧 schema 写入）
        rows = [{"id": chunk_ids[i], "vector": vecs[i],
                 "content": chunks[i].content, "session_id": self.session_id}
                for i in range(len(chunks))]
        if self._table_has_coords:
            for i, r in enumerate(rows):
                r["chunk_index"] = i
                r["source_pos"] = int(getattr(chunks[i], "source_pos", 0) or 0)
                r["chapter_index"] = int(getattr(chunks[i], "chapter_index", -1) or -1)
                r["chapter_title"] = str(getattr(chunks[i], "source_title", "") or "")
        self._table.add(rows)
        self._maybe_create_vector_index(self._table, len(rows))
        # 为静态切片建全文索引，启用混合检索(向量+BM25)；events 表增量追加，不建 FTS。
        try:
            self._table.create_fts_index("content", replace=True)
            self._fts_ready = True
            logger.info("[Preprocessor] Created FTS index on chunks.content (hybrid search enabled)")
        except Exception as e:
            logger.debug("[Preprocessor] FTS index skipped (fallback to vector-only): %s", e)
        logger.info("[Preprocessor] LanceDB indexed %d chunks (dim=%d)", len(rows), dim)

        self._result = PreprocessResult(
            session_id=self.session_id, chunks=list(chunks),
            high_freq_entities=high_freq, low_freq_entities=low_freq,
            entity_aliases=all_entities,
            total_chunks=len(chunks), total_entities=len(all_entities),
            entity_frequencies=entity_freq, entity_chunk_coverage=entity_chunk_cov,
            chapters=chapters_json)
        return self._result

    @staticmethod
    def _maybe_create_vector_index(table: Any, n_rows: int) -> None:
        """数据量足够大时为向量列建 IVF 索引以加速检索；
        小数据集 (< 256 行) LanceDB 暴力 KNN 更快且 IVF 训练样本不足，跳过。"""
        if n_rows < 256:
            return
        try:
            table.create_index(metric="cosine", vector_column_name="vector")
            logger.info("[Preprocessor] Created LanceDB vector index (rows=%d)", n_rows)
        except Exception as e:
            logger.debug("[Preprocessor] Vector index skipped: %s", e)

    def set_progress_callback(self, cb: Any) -> None:
        """Set callback for long-running phases. Called as cb(current, total)."""
        self._progress_cb = cb

    def close(self) -> None:
        self._http.close()
        self._table = None
        self._db = None

    def drop_tables(self) -> None:
        """物理删除当前会话的 LanceDB 表，回收磁盘空间。"""
        if self._db is None:
            return
        patterns = (f"deduction_chunks_{self.session_id}", f"deduction_events_{self.session_id}")
        for name in self._db.table_names():
            if name in patterns:
                try:
                    self._db.drop_table(name)
                    logger.info("[Preprocessor] Dropped table: %s", name)
                except Exception as e:
                    logger.warning("[Preprocessor] Failed to drop %s: %s", name, e)
