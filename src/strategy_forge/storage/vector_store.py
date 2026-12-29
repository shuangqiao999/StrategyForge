"""sqlite-vec 向量存储 — LanceDB 的嵌入式替换（单文件、零重量级依赖）。

背景：向量规模 = 书籍 chunk（百~千级）+ 会话事件记忆（百级），万级以内
暴力精确 KNN 毫秒级完成，LanceDB 的 ANN 优势用不上，反而带来 pyarrow
重量级依赖、frozen 路径陷阱与双 schema 兼容 hack。替换为 sqlite-vec
（单二进制扩展，~几百 KB）+ FTS5（SQLite 内置）后：

  - 存储归一：与会话库同属 SQLite 文件族，WAL 事务保证一致性；
  - 混合检索：vec0 KNN + jieba 分词 FTS5 两路召回，RRF 融合（与
    LanceDB hybrid 同语义）；
  - 元数据过滤下推 SQL（=、IN、!= 可直接进 KNN 查询；NOT IN 会破坏
    vec0 的 KNN 解析器，须走子查询外滤——见 _vector_search_sql）。

vec0 约束（实测 sqlite-vec 0.1.9 / SQLite 3.45）：
  - 辅助列类型仅支持 TEXT/INTEGER/FLOAT/DOUBLE（REAL/BLOB 触发
    "Unknown table option" 误导报错）；
  - KNN 查询必须带 ORDER BY distance LIMIT k 或 k = ?；
  - INSERT/SELECT 须显式列名（SELECT * 会混入 rowid 伪列）。
"""
from __future__ import annotations

import contextlib
import logging
import re
import sqlite3
import threading
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# 表名白名单：会话/书籍 ID 均为系统生成的 hex/uuid 片段，attach 路径
# 的表名来自 meta.json（持久化数据）——插值进 SQL 前必须校验。
_NAME_RE = re.compile(r"^[A-Za-z0-9_]{1,120}$")

# 两种固定 schema（列序即 DDL 序；priority 用 FLOAT——vec0 不支持 REAL）
CHUNK_COLUMNS: tuple[str, ...] = (
    "id", "vector", "content", "session_id",
    "chunk_index", "source_pos", "chapter_index", "chapter_title",
)
EVENT_COLUMNS: tuple[str, ...] = (
    "event_id", "vector", "content", "agent_id", "round_number",
    "session_id", "priority", "event_type", "visibility", "participants",
)

_RRF_K = 60          # Reciprocal Rank Fusion 平滑常数（标准值）
_FTS_TOKEN_CAP = 32  # 混合检索 FTS 路 token 上限（防超长查询拖垮 bm25）

_jieba_mod: Any = None


def _jieba():
    """jieba 惰性加载（首次分词初始化词典 ~0.7s，进程内缓存）。"""
    global _jieba_mod
    if _jieba_mod is None:
        import jieba
        _jieba_mod = jieba
    return _jieba_mod


def _tokenize(text: str) -> str:
    """CJK 友好分词 → FTS5 查询/索引 token 串（空格连接）。

    FTS5 默认 unicode61 分词器把连续 CJK 当单 token——"事件" 无法命中
    "普通事件"（实测）。jieba 切词后按词索引/查询即恢复词级 BM25。
    """
    jb = _jieba()
    return " ".join(t for t in jb.cut(text or "") if t.strip())


def _fts_query_expr(text: str) -> str:
    """查询文本 → FTS5 MATCH 表达式（OR 连接、逐 token 引号转义）。

    OR 而非 AND：混合检索目的是扩召回，排序交给 bm25；空/纯标点查询
    返回空串（调用方跳过 FTS 路）。
    """
    jb = _jieba()
    toks: list[str] = []
    for t in jb.cut(text or ""):
        t = t.strip()
        if not t or not any(c.isalnum() for c in t):
            continue  # 纯标点/空白：unicode61 视为分隔符，跳过
        toks.append('"' + t.replace('"', '""') + '"')
        if len(toks) >= _FTS_TOKEN_CAP:
            break
    return " OR ".join(toks)


class VecStore:
    """单文件 sqlite-vec 存储：多张 vec0 虚拟表 + jieba FTS5 镜像表。

    线程模型：单连接 check_same_thread=False + RLock 串行化全部操作
    （add_event_memory 经 asyncio.to_thread 落工作线程，检索在事件
    循环/优化器线程——与 book_store 同规矩，另加锁防同连接并发）。
    跨进程（书籍摄入与会话并存）由 WAL + busy_timeout 兜底。
    """

    def __init__(self, db_path: str | Path) -> None:
        self._path = Path(db_path)
        self._lock = threading.RLock()
        self._conn: sqlite3.Connection | None = None
        # 建表时登记的 schema（attach 既有表按表名前缀识别兜底）
        self._schemas: dict[str, tuple[str, ...]] = {}
        self._connect()

    # ── 连接生命周期 ──

    def _connect(self) -> None:
        import sqlite_vec

        self._conn = sqlite3.connect(str(self._path), check_same_thread=False,
                                     timeout=10.0)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=NORMAL")
        self._conn.execute("PRAGMA busy_timeout=10000")
        # frozen 模式：vec0.dll 经 PyInstaller collect_data_files 落在包
        # 目录（_internal/sqlite_vec/），sqlite_vec.loadable_path() 按
        # __file__ 解析，与开发环境同一路径逻辑。
        self._conn.enable_load_extension(True)
        sqlite_vec.load(self._conn)

    def close(self) -> None:
        with self._lock:
            if self._conn is not None:
                with contextlib.suppress(Exception):  # pragma: no cover
                    self._conn.close()
                self._conn = None

    @property
    def conn(self) -> sqlite3.Connection:
        if self._conn is None:
            raise RuntimeError("VecStore 已关闭")
        return self._conn

    # ── 内部工具 ──

    @staticmethod
    def _check_name(name: str) -> str:
        if not _NAME_RE.match(name or ""):
            raise ValueError(f"非法表名: {name!r}")
        return name

    def _cols(self, name: str) -> tuple[str, ...]:
        cols = self._schemas.get(name)
        if cols is not None:
            return cols
        # attach 既有表（本进程未建过）：表名前缀识别（命名由本系统掌控）
        return EVENT_COLUMNS if "events" in name else CHUNK_COLUMNS

    @staticmethod
    def _vec_blob(vec: Sequence[float]) -> bytes:
        import sqlite_vec
        return sqlite_vec.serialize_float32(list(vec))

    # ── 表生命周期 ──

    def create_chunks_table(self, name: str, dim: int) -> None:
        self._check_name(name)
        with self._lock:
            self._create_vec0(name, dim, CHUNK_COLUMNS)

    def create_events_table(self, name: str, dim: int) -> None:
        self._check_name(name)
        with self._lock:
            self._create_vec0(name, dim, EVENT_COLUMNS)

    def _create_vec0(self, name: str, dim: int,
                     columns: tuple[str, ...]) -> None:
        if self.table_exists(name):
            self._schemas[name] = columns
            return
        if dim <= 0:
            raise ValueError(f"向量维度非法: {dim}")
        aux = ", ".join(f"{c} {_sqlite_type(c)}"
                        for c in columns if c != "vector")
        ddl = (f"CREATE VIRTUAL TABLE {name} USING vec0("
               f"{aux}, vector float[{dim}] distance_metric=cosine)")
        self.conn.execute(ddl)
        self._schemas[name] = columns
        logger.debug("[VecStore] created vec0 table %s (dim=%d)", name, dim)

    def table_exists(self, name: str) -> bool:
        with self._lock:
            row = self.conn.execute(
                "SELECT 1 FROM sqlite_master WHERE name = ? LIMIT 1",
                (name,)).fetchone()
            return row is not None

    def drop_table(self, name: str) -> None:
        """删表（连同 FTS 镜像）。不存在的表静默跳过。"""
        self._check_name(name)
        with self._lock:
            for t in (name, f"{name}_fts"):
                try:
                    self.conn.execute(f"DROP TABLE IF EXISTS {t}")
                except sqlite3.OperationalError as e:
                    logger.warning("[VecStore] drop %s 失败: %s", t, e)
            self._schemas.pop(name, None)
            self.conn.commit()

    def row_count(self, name: str) -> int:
        self._check_name(name)
        with self._lock:
            try:
                return int(self.conn.execute(
                    f"SELECT count(*) FROM {name}").fetchone()[0])
            except sqlite3.Error:
                return 0

    def dim_of(self, name: str) -> int:
        """从 DDL 解析向量维度（attach 时探测；失败返回 0）。"""
        with self._lock:
            try:
                row = self.conn.execute(
                    "SELECT sql FROM sqlite_master WHERE name = ?",
                    (name,)).fetchone()
            except sqlite3.Error:
                return 0
        if not row or not row[0]:
            return 0
        m = re.search(r"float\[(\d+)\]", row[0])
        return int(m.group(1)) if m else 0

    def has_coords(self, name: str) -> bool:
        """chunk 表是否带叙事时序坐标列（旧版本残留表兼容探测）。"""
        with self._lock:
            try:
                row = self.conn.execute(
                    "SELECT sql FROM sqlite_master WHERE name = ?",
                    (name,)).fetchone()
            except sqlite3.Error:
                return False
        return bool(row and row[0] and "chapter_index" in row[0])

    def has_fts(self, name: str) -> bool:
        with self._lock:
            row = self.conn.execute(
                "SELECT 1 FROM sqlite_master WHERE name = ? LIMIT 1",
                (f"{name}_fts",)).fetchone()
            return row is not None

    # ── 写入 ──

    def add_chunk_rows(self, name: str, rows: list[dict]) -> None:
        """批量写入 chunk 行（单事务）。rows 键须匹配 CHUNK_COLUMNS。"""
        self._check_name(name)
        cols = self._cols(name)
        sql = (f"INSERT INTO {name}({', '.join(cols)}) "
               f"VALUES({', '.join('?' * len(cols))})")
        payload = [self._row_payload(cols, r) for r in rows]
        with self._lock:
            self.conn.executemany(sql, payload)
            self.conn.commit()

    def add_event_row(self, name: str, row: dict) -> None:
        self._check_name(name)
        cols = self._cols(name)
        sql = (f"INSERT INTO {name}({', '.join(cols)}) "
               f"VALUES({', '.join('?' * len(cols))})")
        with self._lock:
            self.conn.execute(sql, self._row_payload(cols, row))
            self.conn.commit()

    def _row_payload(self, cols: tuple[str, ...], row: dict) -> list:
        out: list = []
        for c in cols:
            v = row.get(c)
            if c == "vector":
                out.append(self._vec_blob(v) if v is not None else None)
            elif c == "priority":
                out.append(float(v) if v is not None else 0.5)
            elif c in ("chunk_index", "source_pos", "chapter_index",
                       "round_number"):
                # vec0 INTEGER 辅助列不接受 NULL（实测报错
                # "Expected integer for INTEGER metadata column"）→ 缺省 0
                out.append(int(v) if v is not None else 0)
            else:
                out.append(v if v is not None else
                           ("" if c in ("content", "session_id", "event_id",
                                        "id", "agent_id", "event_type",
                                        "visibility", "participants",
                                        "chapter_title") else None))
        return out

    # ── FTS5 镜像（jieba 分词，rowid 与 vec0 表对齐） ──

    def build_fts(self, name: str) -> None:
        """(重)建 name 的 jieba FTS 镜像表。事件表增量写入后整表重建
        （每轮至多一次，调用方持 dirty 标志控频）；chunk 表摄入后建一次。"""
        self._check_name(name)
        fts = f"{name}_fts"
        with self._lock:
            self.conn.execute(f"DROP TABLE IF EXISTS {fts}")
            self.conn.execute(f"CREATE VIRTUAL TABLE {fts} USING fts5(tokens)")
            rows = self.conn.execute(
                f"SELECT rowid, content FROM {name}").fetchall()
            if rows:
                self.conn.executemany(
                    f"INSERT INTO {fts}(rowid, tokens) VALUES(?, ?)",
                    [(rid, _tokenize(str(content or ""))) for rid, content in rows])
            self.conn.commit()
        logger.debug("[VecStore] rebuilt FTS mirror %s (%d rows)", fts, len(rows))

    def sync_fts(self, name: str) -> None:
        """增量维护 FTS 镜像：只分词补入 rowid 大于镜像当前最大 rowid
        的行（水位线取自 DB 状态而非内存——跨进程安全；vec0 rowid 随
        插入单调递增且无单行删除，仅 drop_table 整表删）。镜像不存在
        时回退全量 build_fts。

        动机：事件表混合检索每轮需刷新镜像，全量重建为 O(全表) jieba
        分词（500 行实测 ~167ms/轮）；增量只处理新增行（~1ms/轮）。"""
        self._check_name(name)
        with self._lock:
            if not self.has_fts(name):
                self.build_fts(name)
                return
            fts = f"{name}_fts"
            wm = int(self.conn.execute(
                f"SELECT coalesce(max(rowid), 0) FROM {fts}").fetchone()[0])
            rows = self.conn.execute(
                f"SELECT rowid, content FROM {name} WHERE rowid > ?",
                (wm,)).fetchall()
            if rows:
                self.conn.executemany(
                    f"INSERT INTO {fts}(rowid, tokens) VALUES(?, ?)",
                    [(rid, _tokenize(str(content or "")))
                     for rid, content in rows])
                self.conn.commit()
        logger.debug("[VecStore] synced FTS mirror %s (+%d rows, watermark=%d)",
                     fts, len(rows), wm)

    # ── 检索 ──

    def vector_search(self, name: str, query_vec: Sequence[float], k: int,
                      exclude_event_types: Iterable[str] = (),
                      ) -> list[dict]:
        """暴力精确 KNN（cosine distance = 1 - cos_sim，与 LanceDB _distance
        同约定）。exclude_event_types 经子查询外滤（NOT IN 直接进 KNN
        查询会破坏 vec0 解析器）。返回行 dict 含 _distance。

        结果行不含 vector 列（下游只读元数据+_distance，省每行 4KB blob
        物化；KNN 本身仅物化 LIMIT 行，此优化为内存卫生）。"""
        self._check_name(name)
        k = max(1, int(k))
        cols = tuple(c for c in self._cols(name) if c != "vector")
        blob = self._vec_blob(query_vec)
        excl = tuple(exclude_event_types)
        with self._lock:
            if excl and "event_type" in cols:
                ph = ", ".join("?" * len(excl))
                inner = (f"SELECT rowid, {', '.join(cols)}, distance FROM {name} "
                         f"WHERE vector MATCH ? ORDER BY distance LIMIT ?")
                sql = (f"SELECT * FROM ({inner}) "
                       f"WHERE event_type NOT IN ({ph})")
                params: tuple = (blob, k, *excl)
            else:
                sql = (f"SELECT rowid, {', '.join(cols)}, distance FROM {name} "
                       f"WHERE vector MATCH ? ORDER BY distance LIMIT ?")
                params = (blob, k)
            rows = self._rows(self.conn.execute(sql, params))
            for r in rows:
                # 统一 LanceDB 约定键名 _distance（消费方按此读相似度）
                r["_distance"] = r.pop("distance", 10.0)
            return rows

    # 排除分支内层窗口倍数：NOT IN 依赖 vec0 辅助列、进不了内层 FTS 查询，
    # 内层先取 k×倍 窗口再外滤；滤后不足 k 时回退精确全 JOIN（见 fts_search）。
    _FTS_EXCL_MARGIN = 4

    def fts_search(self, name: str, query_text: str, k: int,
                   exclude_event_types: Iterable[str] = (),
                   ) -> list[dict]:
        """FTS5 bm25 检索（jieba 分词镜像表）。镜像缺失/查询无有效
        token 时返回空列表（调用方降级纯向量）。

        性能形态（2000 chunk 实测 1568ms → 3ms，522x）：旧形态先
        fts JOIN vec0 全匹配行再 LIMIT——每匹配行触发一次 vec0 虚拟表
        点查（~0.8ms/行），且 LIMIT 前无法剪枝。现内层子查询仅走 FTS
        倒排索引取 top-k rowid+score，外层只对 k 行做 vec0 点查。

        排除分支（NOT IN 依赖 vec0 辅助列，进不了内层 FTS 查询）：内层
        取 k×_FTS_EXCL_MARGIN 窗口先滤，滤后不足 k 行时回退旧式精确
        全 JOIN——常规路径快、病态路径（排除类霸占高分窗口）仍精确。

        结果按 bm25 相关性序（与旧形态一致）；不含 vector 列。"""
        self._check_name(name)
        if not self.has_fts(name):
            return []
        expr = _fts_query_expr(query_text)
        if not expr:
            return []
        k = max(1, int(k))
        fts = f"{name}_fts"
        cols = tuple(c for c in self._cols(name) if c != "vector")
        sel = ", ".join(f"{name}.{c}" for c in cols)
        excl = tuple(exclude_event_types)
        with self._lock:
            if excl and "event_type" in cols:
                ph = ", ".join("?" * len(excl))
                inner = (f"SELECT rowid, bm25({fts}) AS _score FROM {fts} "
                         f"WHERE {fts} MATCH ? ORDER BY _score LIMIT ?")
                # 快路占位符按 SQL 文本序：内层 MATCH → 内层 LIMIT →
                # 外层 NOT IN → 外层 LIMIT
                sql_fast = (f"SELECT {name}.rowid AS rowid, {sel} "
                            f"FROM ({inner}) f JOIN {name} "
                            f"ON {name}.rowid = f.rowid "
                            f"WHERE {name}.event_type NOT IN ({ph}) "
                            f"ORDER BY f._score LIMIT ?")
                out = self._rows(self.conn.execute(
                    sql_fast, (expr, k * self._FTS_EXCL_MARGIN, *excl, k)))
                if len(out) < k:
                    # 窗口被排除类占满 → 回退精确形态（过滤先于 LIMIT）
                    sql_exact = (f"SELECT {name}.rowid AS rowid, {sel} "
                                 f"FROM {fts} JOIN {name} "
                                 f"ON {name}.rowid = {fts}.rowid "
                                 f"WHERE {fts} MATCH ? "
                                 f"AND {name}.event_type NOT IN ({ph}) "
                                 f"ORDER BY bm25({fts}) LIMIT ?")
                    out = self._rows(self.conn.execute(
                        sql_exact, (expr, *excl, k)))
                return out
            # 基础分支：内层 LIMIT 即最终 k，外层无需再 LIMIT
            sql = (f"SELECT {name}.rowid AS rowid, {sel} "
                   f"FROM (SELECT rowid, bm25({fts}) AS _score FROM {fts} "
                   f"WHERE {fts} MATCH ? ORDER BY _score LIMIT ?) f "
                   f"JOIN {name} ON {name}.rowid = f.rowid "
                   f"ORDER BY f._score")
            return self._rows(self.conn.execute(sql, (expr, k)))

    @staticmethod
    def _rows(cur: sqlite3.Cursor) -> list[dict]:
        names = [d[0] for d in cur.description]
        return [dict(zip(names, r, strict=True)) for r in cur.fetchall()]

    def hybrid_search(self, name: str, query_vec: Sequence[float],
                      query_text: str, k: int,
                      exclude_event_types: Iterable[str] = (),
                      ) -> list[dict]:
        """向量 KNN + FTS bm25 两路召回，RRF 融合排序（与 LanceDB
        query_type="hybrid" 同语义）。FTS 路不可用时退化为纯向量。"""
        k = max(1, int(k))
        vec_rows = self.vector_search(name, query_vec, k * 2,
                                      exclude_event_types)
        fts_rows = self.fts_search(name, query_text, k * 2,
                                   exclude_event_types)
        if not fts_rows:
            return vec_rows[:k]
        if not vec_rows:
            # FTS 独有命中（向量路全被排除/未中）：按 bm25 序返回
            return fts_rows[:k]
        scores: dict[int, float] = {}
        for rank, r in enumerate(vec_rows, 1):
            scores[int(r["rowid"])] = scores.get(int(r["rowid"]), 0.0) + 1.0 / (_RRF_K + rank)
        for rank, r in enumerate(fts_rows, 1):
            scores[int(r["rowid"])] = scores.get(int(r["rowid"]), 0.0) + 1.0 / (_RRF_K + rank)
        order = sorted(scores, key=lambda rid: -scores[rid])[:k]
        dist = {int(r["rowid"]): r.get("_distance") for r in vec_rows}
        by_rid = {int(r["rowid"]): r for r in vec_rows + fts_rows}
        out: list[dict] = []
        for rid in order:
            r = dict(by_rid[rid])
            d = dist.get(rid)
            r["_distance"] = float(d) if d is not None else 10.0
            out.append(r)
        return out

    def scan_rows(self, name: str, where_sql: str, params: Sequence = (),
                  limit: int = 100) -> list[dict]:
        """无 MATCH 的辅助列扫描（指令检索等元数据过滤场景）。"""
        self._check_name(name)
        cols = self._cols(name)
        sql = (f"SELECT {', '.join(cols)} FROM {name} "
               f"WHERE {where_sql} LIMIT ?")
        with self._lock:
            cur = self.conn.execute(sql, (*params, max(1, int(limit))))
            names = [d[0] for d in cur.description]
            return [dict(zip(names, r, strict=True)) for r in cur.fetchall()]

    def all_rows(self, name: str) -> list[dict]:
        """全表读取（暂停/恢复重建 PreprocessResult 用）。"""
        self._check_name(name)
        cols = self._cols(name)
        with self._lock:
            cur = self.conn.execute(f"SELECT {', '.join(cols)} FROM {name}")
            return [dict(zip(cols, r, strict=True)) for r in cur.fetchall()]


def _sqlite_type(col: str) -> str:
    """列名 → vec0 辅助列类型（vec0 不支持 REAL/BLOB，浮点用 FLOAT）。"""
    if col in ("vector",):
        raise ValueError("vector 列由 DDL 模板单独处理")
    if col == "priority":
        return "FLOAT"
    if col in ("chunk_index", "source_pos", "chapter_index", "round_number"):
        return "INTEGER"
    return "TEXT"
