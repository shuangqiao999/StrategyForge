"""Deduction Engine Preprocessor — semantic chunking + LanceDB indexing + hybrid retrieval.

Embedding calls use synchronous HTTP (requests); LLM entity discovery uses async.
"""
from __future__ import annotations

import asyncio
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
    # P3-4②: 向量索引降级标记（维度探测失败/批量嵌入失败时非空）——
    # 本次预处理无原文召回可用，编排器写入会话日志让用户可见
    # （书籍模式有行数守卫快速失败，会话模式旧版静默带残缺跑完全程）。
    index_degraded: str = ""


class DeductionPreprocessor:
    @staticmethod
    def _env_int(name: str, default: int) -> int:
        """环境变量整数解析：非法值回退默认 + warning（见 __init__ P3-5 注释）。"""
        raw = os.getenv(name, "")
        if not raw:
            return default
        try:
            return int(raw)
        except (TypeError, ValueError):
            logger.warning("[Preprocessor] 环境变量 %s=%r 非整数，回退默认 %d",
                           name, raw, default)
            return default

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
        # P3-5 修复：env 解析旧版裸 int()——.env 手误（如 =auto）会从构造器抛
        # 裸 ValueError，全部会话创建/书籍摄入瘫痪且难定位；"0" 前缀长度会让
        # 所有嵌入输入变空串 → 全库向量趋同、检索静默变垃圾。现非法值回退
        # 默认 + warning，前缀/片段宽度钳制 ≥1。
        self._INDEX_PREFIX_LEN = max(
            1, self._env_int("FORGE_INDEX_PREFIX_LEN", int(_reg.chunk_size)))
        # 召回时按实体名定位的片段宽度（决策期每片段带回的字符数）。
        self._recall_snippet_chars = max(1, self._env_int("FORGE_RECALL_SNIPPET_CHARS", 600))

        self._db: Any = None
        self._table: Any = None
        self._event_table: Any = None
        self._event_table_name: str = ""
        self._dim: int = 0
        self._result: PreprocessResult | None = None
        # P1: 当前 chunk 表是否带叙事时序坐标列（旧表写入兼容开关——
        # LanceDB 无 ALTER ADD COLUMN，旧表只能按旧 schema 写入）
        self._table_has_coords: bool = False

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
        # P3-2: 事件表写入失败计数（三段 schema fallback 全失败——维度不匹配/
        # 磁盘满/未知 schema 变体）。旧版异常直接上抛、preprocessor 内无日志，
        # 量化模式调用方仅 debug 级 → 事件记忆缺失近乎不可观测。
        self.event_write_failures: int = 0
        # P2-1: 召回/检索失败计数——旧版 4 处裸 return []（嵌入失败/搜索异常），
        # 嵌入服务故障或换模型后召回全灭无迹可查。
        self.retrieval_failures: int = 0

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
        # P1: 叙事时序坐标列（chunk_index/source_pos/chapter_index/chapter_title）
        # ——通用叙事时序元数据，摄入时写入，供溯源/审计查询。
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

    def attach_chunk_table(self, table_name: str, rebuild_result: bool = False) -> bool:
        """挂载已存在的 chunk 表（书籍摄入产物 book_chunks_<bid> 或会话
        自有表 deduction_chunks_<sid>）做检索。

        书籍会话不重跑 preprocess——chunk 向量/FTS 索引在摄入时已建好，
        所有引用该书的会话共享同一张表（只读）。挂载后 retrieve_for_entity
        等检索路径照常工作；事件表按需初始化（会话私有，写入不污染书籍资产）。
        rebuild_result=True 时额外从表内容重建 PreprocessResult 骨架（非书籍
        会话暂停/恢复用： chunks/坐标可读回，频次/别名数据无持久化只能置空）。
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
        # P2-1 修复：维度一致性校验——表由历史嵌入模型建成，当前模型维度不
        # 匹配时向量查询必败（被调用方裸 except 吞掉 → 召回静默归零无迹可查；
        # 维度恰相同而模型不同时更隐蔽：检索"正常"但内容无关）。不匹配时
        # ERROR 留痕并把 _dim 切到当前模型维度——事件表是会话私有的，按当前
        # 维度建（动态事件记忆仍可用）；旧表原文检索牺牲（失败留痕，见
        # _note_retrieval_failure）。
        if self._dim > 0:
            cur_dim = self._auto_detect_dim()
            if cur_dim > 0 and cur_dim != self._dim:
                logger.error(
                    "[Preprocessor] 嵌入模型维度不匹配：表 %s dim=%d（历史模型建成），"
                    "当前模型 dim=%d——该表原文检索将不可用（失败会留痕）。"
                    "请重建索引（书籍：删除后重新摄入；会话：清数据重推）或换回原嵌入模型。"
                    "事件记忆按当前模型维度新建。",
                    table_name, self._dim, cur_dim)
                self._dim = cur_dim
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
        logger.info("[Preprocessor] 已挂载 chunk 表 %s (dim=%d, fts=%s)",
                    table_name, self._dim, self._fts_ready)
        if rebuild_result:
            try:
                self.rebuild_result_from_table()
            except Exception as e:
                logger.warning("[Preprocessor] 从表重建预处理结果失败"
                               "（原文召回可用，频次/别名数据缺失）: %s", e)
        return True

    def rebuild_result_from_table(self) -> PreprocessResult:
        """从已挂载的 chunk 表重建 PreprocessResult（非书籍会话暂停/恢复）。

        chunks 与叙事时序坐标可从 LanceDB 读回；实体频次/别名/覆盖度是
        纯内存数据（无持久化），重建后置空——注册中心/智能体工厂退化为
        精确名匹配模式（好过不挂载：原文召回、事件记忆、干预指令全部可用）。
        """
        if self._table is None:
            raise RuntimeError("未挂载 chunk 表")
        from strategy_forge.core.chunker import ChunkResult
        rows = self._table.to_arrow().to_pylist()
        chunks: list[Any] = []
        for r in rows:
            content = str(r.get("content", "") or "")
            ci = r.get("chunk_index")
            chunks.append(ChunkResult(
                index=int(ci) if ci is not None else len(chunks),
                content=content,
                token_estimate=max(1, len(content) // 2),
                source_title=str(r.get("chapter_title", "") or ""),
                source_pos=int(r.get("source_pos") or 0),
                chapter_index=int(r.get("chapter_index"))
                if r.get("chapter_index") is not None else -1,
            ))
        self._result = PreprocessResult(
            session_id=self.session_id, chunks=chunks,
            high_freq_entities={}, low_freq_entities={},
            entity_aliases={}, total_chunks=len(chunks), total_entities=0,
            entity_frequencies={}, entity_chunk_coverage={},
            chapters=[],
        )
        logger.info("[Preprocessor] 从表重建预处理结果: %d chunks（频次/别名为空）",
                    len(chunks))
        return self._result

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

    def _note_retrieval_failure(self, where: str, e: Exception) -> None:
        """P2-1②: 召回/检索失败可观测性——计数 + 前 3 次/周期 warning。

        旧版 4 处裸 return []：嵌入服务故障/维度不匹配时召回全灭、
        智能体在无原文状态下继续运行，服务端无任何日志可查。"""
        self.retrieval_failures += 1
        n = self.retrieval_failures
        if n <= 3 or n % 50 == 0:
            logger.warning("[Preprocessor] %s 失败 (#%d): %s", where, n, e)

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
        """分批嵌入 POST（16 条/批）+ 按响应 index 字段重排。

        P3-4: 旧版全量单 POST（100 万字符材料 ≈167 块 ~1MB payload），慢硬件
        上 120s 超时即整体失败且恒超时则书永远无法摄入；分批后每批独立超时。
        P3-8: OpenAI 兼容规范允许响应 data 乱序（index 字段即为重排而设），
        旧版依赖服务端保序——某代理重排时向量与块静默错位（维度一致、无报错、
        语义垃圾）。另加返回数量校验，缺失向量显式报错而非下游 IndexError。
        """
        prefixed = [t[:self._INDEX_PREFIX_LEN] for t in texts]
        out: list[list[float]] = []
        batch = 16
        for start in range(0, len(prefixed), batch):
            chunk = prefixed[start:start + batch]
            r = self._http.post(self._embed_url, json={
                "input": chunk,
                "model": self._embed_model,
            }, timeout=120)
            r.raise_for_status()
            data = r.json()["data"]
            with contextlib.suppress(TypeError, ValueError, AttributeError):
                # 无 index 字段时 sorted 键退化不报错，保持服务端顺序（向后兼容）
                data = sorted(data, key=lambda d: int(d.get("index", 0)))
            if len(data) != len(chunk):
                raise RuntimeError(
                    f"嵌入服务返回 {len(data)} 条向量，期望 {len(chunk)} 条"
                    f"（batch {start // batch}）")
            out.extend(d["embedding"] for d in data)
        return out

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
                try:
                    # Fallback for old tables without priority/event_type columns
                    self._event_table.add([{
                        "event_id": str(uuid.uuid4()),
                        "vector": vec, "content": content,
                        "agent_id": agent_id, "round_number": round_number,
                        "session_id": self.session_id,
                    }])
                except Exception as e3:
                    # P3-2 修复：三段写入全失败（维度不匹配/磁盘满/未知 schema
                    # 变体）——旧版异常直接上抛、此处无日志，量化模式调用方仅
                    # debug 级 → 事件记忆缺失近乎不可观测。计数 + 周期 warning。
                    self.event_write_failures += 1
                    n = self.event_write_failures
                    if n <= 3 or n % 50 == 0:
                        logger.warning(
                            "[Preprocessor] add_event_memory 写入失败 (#%d): %s", n, e3)
                    return
        # 事件表已变更，标记 FTS 索引需在下次检索前重建（每轮至多一次）
        self._event_fts_dirty = True

    def retrieve_latest_intervention(self) -> dict | None:
        """检索最近的一条用户干预或不可变目标指令。

        兼容接口：内部走 retrieve_directives(limit=1)。多条指令场景
        （推演前目标 + 导演提示并存）请用 retrieve_directives。
        """
        directives = self.retrieve_directives(limit=1)
        return directives[0] if directives else None

    def retrieve_directives(self, limit: int = 3) -> list[dict]:
        """检索按优先级排序的前 N 条外部指令（干预/不可变目标/导演提示）。

        锚点链路修复：旧版只返回最高优先级一条——高优先级指令在场时会
        遮蔽其余锚点（不可变目标/导演提示），决策 prompt 的「外部指令」
        槽位丢失锚点信息。现按 (-priority, -round_number) 排序、内容去重
        后返回至多 limit 条。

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
        except Exception as e:
            self._note_retrieval_failure(
                f"retrieve_dynamic_events 嵌入('{query_text[:40]}')", e)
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
        except Exception as e:
            # 混合检索若因索引/版本异常失败，兜底回退纯向量
            if hybrid:
                try:
                    raw = (self._event_table.search(query_vec).metric("cosine")
                           .limit(fetch_k).to_list())
                    hybrid = False
                except Exception as e2:
                    self._note_retrieval_failure(
                        "retrieve_dynamic_events 向量搜索(hybrid 回退)", e2)
                    return []
            else:
                self._note_retrieval_failure("retrieve_dynamic_events 向量搜索", e)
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
        cache_key = (entity_name, top_k,
                     frozenset(must_contain) if must_contain else None)
        with self._cache_lock:
            cached = self._recall_cache.get(cache_key)
            if cached is not None:
                self.recall_cache_hits += 1
                return list(cached)
        try:
            query_vec = self._sync_embed_single(entity_name)
        except Exception as e:
            self._note_retrieval_failure(f"retrieve_for_entity 嵌入('{entity_name}')", e)
            return []
        try:
            raw = self._hybrid_or_vector_search(self._table, query_vec, entity_name,
                                                top_k * 3)
        except Exception as e:
            self._note_retrieval_failure(f"retrieve_for_entity 搜索('{entity_name}')", e)
            return []
        results: list[str] = []
        seen: set[str] = set()
        for r in raw:
            content = r.get("content", "")
            if not content or content in seen:
                continue
            if must_contain and not any(kw in content for kw in must_contain):
                continue
            seen.add(content)
            results.append(self._snippet_around(content, entity_name, self._recall_snippet_chars))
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

    def _hybrid_or_vector_search(self, table, query_vec, query_text, fetch_k):
        if self._fts_ready and query_text:
            return (table.search(query_type="hybrid")
                    .vector(query_vec).text(query_text)
                    .limit(fetch_k).to_list())
        return table.search(query_vec).metric("cosine").limit(fetch_k).to_list()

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
        # P2 修复：jieba 分词 + 逐别名 findall 计数是 CPU 密集操作（长材料
        # 数秒级），旧版直接在事件循环里跑会冻结全部在途请求（SSE 心跳、
        # 状态轮询）。移入工作线程。
        def _extract_and_count() -> tuple[dict, dict, dict, dict, dict]:
            ents = extract_named_entities(source, top_k=1000, min_freq=1)
            _hf: dict[str, set[str]] = {}
            _lf: dict[str, set[str]] = {}
            _freq: dict[str, int] = {}
            _cov: dict[str, int] = {}
            for std_name, aliases in ents.items():
                count = len(re.findall(re.escape(std_name), source))
                for alias in aliases:
                    # P2-8: 双向排除子串重叠——alias ⊂ std_name 与 std_name ⊂ alias
                    # 都会与 std_name 的 findall 重复计数（如 std="美国"、
                    # alias="美国国防部"：后者的每次出现都已含"美国"）。
                    if alias != std_name and alias not in std_name and std_name not in alias:
                        count += len(re.findall(re.escape(alias), source))
                _freq[std_name] = count
                _cov[std_name] = sum(
                    1 for ct in chunk_texts
                    if std_name in ct or any(a in ct for a in aliases))
                if count >= 2:
                    _hf[std_name] = aliases
                else:
                    _lf[std_name] = aliases
            return ents, _hf, _lf, _freq, _cov

        all_entities, high_freq, low_freq, entity_freq, entity_chunk_cov = \
            await asyncio.to_thread(_extract_and_count)
        logger.info("[Preprocessor] Entities (jieba): %d total, %d high-freq, %d low-freq",
                    len(all_entities), len(high_freq), len(low_freq))

        # 3. LanceDB vector indexing
        dim = self._auto_detect_dim()
        self._dim = dim
        if dim <= 0:
            logger.error("[Preprocessor] 维度探测失败（嵌入服务不可用或未配置），"
                         "跳过 LanceDB 索引——本次预处理无原文召回")
            self._result = PreprocessResult(
                session_id=self.session_id, chunks=list(chunks),
                high_freq_entities=high_freq, low_freq_entities=low_freq,
                # P2-7: 与另两条返回路径对齐——旧版漏传 entity_aliases，
                # 嵌入服务故障时下游（entity_registry 词典加载/graph_builder
                # 别名归一）拿到空字典，实体治理降级为无别名模式。
                entity_aliases=all_entities,
                total_chunks=len(chunks), total_entities=len(all_entities),
                entity_frequencies=entity_freq, entity_chunk_coverage=entity_chunk_cov,
                chapters=chapters_json,
                index_degraded="维度探测失败（嵌入服务不可用或未配置）")
            return self._result

        # P0 修复：重跑幂等——旧版 _table.add() 是追加式：阶段 2 重跑
        # （失败重试 / 早期取消后恢复重跑）时 chunk 向量翻倍、挤占 top_k×3
        # 检索预算（去重后有效召回缩水），事件表残留还会把上一轮次的事件
        # 记忆混入新一轮动态召回。会话表私有（deduction_*_<sid>）先清后建；
        # 书籍共享表（book_chunks_<bid>）不在清理范围（book_ingest 自带
        # 续传保护，先 drop_table 再 preprocess）。
        self.drop_tables()
        self._table = None
        self._event_table = None

        self._ensure_table(dim)
        self._ensure_event_table(dim)

        chunk_ids = [f"chunk-{uuid.uuid4().hex[:8]}" for _ in chunks]
        chunk_prefixes = [c.content[:self._INDEX_PREFIX_LEN] for c in chunks]
        try:
            vecs = self._sync_embed_batch(chunk_prefixes)
        except Exception as e:
            # P3-4②: 旧版仅 warning 后带空向量表跑完全程——大会话静默退化
            # 为无原文召回且用户无感知。现显式标记降级（编排器写会话日志）。
            logger.error("[Preprocessor] 批量嵌入失败，本次预处理无原文召回: %s", e)
            self._result = PreprocessResult(
                session_id=self.session_id, chunks=list(chunks),
                high_freq_entities=high_freq, low_freq_entities=low_freq,
                entity_aliases=all_entities,
                total_chunks=len(chunks), total_entities=len(all_entities),
                entity_frequencies=entity_freq, entity_chunk_coverage=entity_chunk_cov,
                chapters=chapters_json,
                index_degraded=f"批量嵌入失败: {str(e)[:200]}")
            return self._result

        # P1: 行携带叙事时序坐标（旧表无坐标列时回退旧 schema 写入）
        rows = [{"id": chunk_ids[i], "vector": vecs[i],
                 "content": chunks[i].content, "session_id": self.session_id}
                for i in range(len(chunks))]
        if self._table_has_coords:
            for i, r in enumerate(rows):
                r["chunk_index"] = i
                r["source_pos"] = int(getattr(chunks[i], "source_pos", 0) or 0)
                # P3-1 修复：0 是 falsy——旧版 `or -1` 把序言/第零回块（前导
                # 合成章 chapter_index=0）写成 -1，章节归属丢失（与同文件
                # rebuild_result_from_table 的 is not None 判断口径对齐）。
                _ci = getattr(chunks[i], "chapter_index", -1)
                r["chapter_index"] = int(_ci) if _ci is not None else -1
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
