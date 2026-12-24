"""P2 书籍持久资产测试：BookStore / 内容哈希寻址 / 块级检查点 /
LanceDB chunk 表挂载 / 图谱物化 / 书籍模式阶段 / 断点续传抽取。

书籍持久资产二期（P2）：长书摄入一次成为持久资产，会话轻量引用 book_id。
"""
import asyncio
import json
import sqlite3

import pytest

from strategy_forge.core.chunker import ChunkResult
from strategy_forge.engine.book_ingest import (
    _load_ckpt,
    _ontology_from_meta,
    _save_ckpt,
    content_hash,
    make_book_id,
)
from strategy_forge.storage.book_store import BookStore
from strategy_forge.storage.session_store import SessionStore

# ── BookStore ──

def test_book_store_crud_and_dedup(tmp_path):
    store = BookStore(tmp_path / "books" / "books.db")
    rec = store.create("b1", "水浒传", "hash-abc", source_chars=100)
    assert rec["book_id"] == "b1"
    assert rec["status"] == "pending"
    assert rec["source_chars"] == 100

    store.update("b1", status="ingesting", stage="graph",
                 progress_json='{"stage": "graph", "chunks_done": 3}')
    rec = store.get("b1")
    assert rec["status"] == "ingesting"
    assert rec["progress_json"] == {"stage": "graph", "chunks_done": 3}

    # 同哈希重复创建 → 返回已有记录（内容哈希寻址幂等）
    rec2 = store.create("b1-dup", "别的标题", "hash-abc")
    assert rec2["book_id"] == "b1"
    assert store.get("b1-dup") is None

    assert store.get_by_hash("hash-abc")["book_id"] == "b1"
    assert store.get_by_hash("nope") is None

    with pytest.raises(ValueError):
        store.update("b1", bad_col=1)

    assert store.list_all()[0]["book_id"] == "b1"
    assert store.delete("b1") is True
    assert store.delete("b1") is False
    assert store.get("b1") is None
    store.close()


# ── 内容哈希 ──

def test_content_hash_deterministic():
    h1 = content_hash("第一回 张天师祈禳瘟疫")
    assert h1 == content_hash("第一回 张天师祈禳瘟疫")
    assert h1 != content_hash("第一回 别的文本")
    bid = make_book_id("水浒传全文")
    assert len(bid) == 16
    assert bid == make_book_id("水浒传全文")
    assert bid != make_book_id("三国演义全文")


# ── 块级检查点 ──

def test_ckpt_roundtrip_and_corruption(tmp_path):
    p = tmp_path / "graph_ckpt.json"
    ckpt = {0: ([{"entity": "宋江"}], []),
            5: ([], [{"source": "宋江", "target": "晁盖"}])}
    _save_ckpt(p, ckpt)
    assert _load_ckpt(p) == ckpt
    # 原子写：无 .tmp 残留
    assert not (tmp_path / "graph_ckpt.json.tmp").exists()
    # 损坏文件 → 空检查点（全量重跑，不崩溃）
    p.write_text("{bad json", encoding="utf-8")
    assert _load_ckpt(p) == {}


# ── 本体持久化重建 ──

def test_ontology_from_meta_roundtrip():
    raw = {"entities": [{"name": "人物", "description": "故事角色"}],
           "relations": [{"name": "结义", "from_type": "人物", "to_type": "人物"}]}
    onto = _ontology_from_meta(raw)
    assert onto is not None
    assert onto.entities[0].name == "人物"
    assert onto.relations[0].name == "结义"
    assert _ontology_from_meta(None) is None
    assert _ontology_from_meta({}) is None


# ── SessionStore book_id 列 + 旧库迁移 ──

def test_session_store_book_id_roundtrip(tmp_path):
    store = SessionStore(tmp_path / "s.db")
    store.create("s1", "t", "mat", book_id="b1")
    row = store.get("s1")
    assert row["book_id"] == "b1"
    assert store.list_all()[0]["book_id"] == "b1"
    # 默认空（普通会话不受影响）
    store.create("s2", "t2", "mat2")
    assert store.get("s2")["book_id"] == ""
    store.close()


def test_session_store_migration_adds_book_id(tmp_path):
    """旧库（无 book_id/报告列）→ _init 的 ALTER 迁移补齐，旧行可读。"""
    db = tmp_path / "old.db"
    conn = sqlite3.connect(str(db))
    conn.execute("""
        CREATE TABLE deduction_sessions (
            id TEXT PRIMARY KEY, title TEXT DEFAULT '', source_material TEXT DEFAULT '',
            status TEXT DEFAULT 'created', phase TEXT DEFAULT 'ontology',
            config_json TEXT DEFAULT '{}', entity_count INTEGER DEFAULT 0,
            relation_count INTEGER DEFAULT 0, agent_count INTEGER DEFAULT 0,
            current_round INTEGER DEFAULT 0, total_rounds INTEGER DEFAULT 10,
            created_at TEXT NOT NULL, updated_at TEXT NOT NULL, error TEXT DEFAULT '',
            report_json TEXT DEFAULT '{}'
        )""")
    conn.execute("""
        CREATE TABLE deduction_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT NOT NULL,
            phase TEXT NOT NULL, message TEXT NOT NULL, timestamp TEXT NOT NULL)""")
    conn.execute("INSERT INTO deduction_sessions (id, title, created_at, updated_at) "
                 "VALUES ('old1', '旧会话', '2024-01-01', '2024-01-01')")
    conn.commit()
    conn.close()

    store = SessionStore(db)  # 触发迁移
    row = store.get("old1")
    assert row is not None
    assert row["book_id"] == ""
    assert row["token_json"] == {}
    # 迁移后可正常写入 book_id
    store.update("old1", book_id="b9")
    assert store.get("old1")["book_id"] == "b9"
    store.close()


# ── LanceDB chunk 表挂载（书籍模式检索层） ──

def _make_book_chunk_table(lance_dir, table_name="book_chunks_b1", dim=4):
    import lancedb
    import pyarrow as pa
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
    db = lancedb.connect(str(lance_dir))
    tbl = db.create_table(table_name, schema=schema)
    tbl.add([{
        "id": "c1", "vector": [0.1] * dim, "content": "宋江私放晁盖",
        "session_id": "b1", "chunk_index": 0, "source_pos": 0,
        "chapter_index": 0, "chapter_title": "第十八回",
    }])
    return db


def test_attach_chunk_table(monkeypatch, tmp_path):
    from strategy_forge.core.config import config
    from strategy_forge.engine.preprocessor import DeductionPreprocessor

    lance_dir = tmp_path / "lancedb"
    _make_book_chunk_table(lance_dir)
    monkeypatch.setattr(config, "deduction_data_dir", tmp_path)

    pp = DeductionPreprocessor(tmp_path, "s1")
    try:
        assert pp.attach_chunk_table("book_chunks_b1") is True
        assert pp._table is not None
        assert pp._dim == 4
        assert pp._table_has_coords is True
        # 事件表按需初始化（会话私有，写入不污染书籍资产）
        assert "deduction_events_s1" in pp._db.table_names()
        # 不存在的表 → False（调用方降级）
        assert pp.attach_chunk_table("book_chunks_nope") is False
    finally:
        pp.close()


# ── 引擎书籍物化 ──

def test_materialize_book_copies_graph_and_provenance(monkeypatch, tmp_path):
    from strategy_forge.core.config import config
    from strategy_forge.engine.engine import DeductionEngine

    monkeypatch.setattr(config, "deduction_data_dir", tmp_path / "data")
    engine = DeductionEngine(tmp_path)
    try:
        book_graph = engine.book_dir("b1") / "graph"
        (book_graph / "kuzu").mkdir(parents=True)
        (book_graph / "kuzu" / "dummy.kuzu").write_text("x", encoding="utf-8")
        (book_graph / "provenance.json").write_text('{"entities": {}}',
                                                    encoding="utf-8")

        engine._materialize_book("s1", "b1")
        dst = tmp_path / "data" / "graphs" / "s1"
        assert (dst / "kuzu" / "dummy.kuzu").exists()
        assert (dst / "provenance.json").read_text(encoding="utf-8") == \
            '{"entities": {}}'

        # 幂等：会话图谱已有内容（重跑/续推）→ 不覆盖推演产物
        marker = dst / "kuzu" / "simulation_data"
        marker.write_text("keep", encoding="utf-8")
        engine._materialize_book("s1", "b1")
        assert marker.read_text(encoding="utf-8") == "keep"

        # 书籍图谱缺失 → FileNotFoundError
        with pytest.raises(FileNotFoundError):
            engine._materialize_book("s2", "nope")
    finally:
        engine.close()


# ── 书籍模式编排阶段 ──

class _FakeStore:
    def __init__(self):
        self.updates: list[tuple] = []

    def update(self, sid, **kw):
        self.updates.append((sid, kw))
        return {"id": sid, **kw}

    def get(self, sid):
        return {"id": sid, "config_json": {}}


class _FakeGraph:
    def count_entities(self):
        return 42

    def count_relations(self):
        return 7


def _noop_log(phase, msg):
    pass


def test_phase1_ontology_skipped_in_book_mode():
    from strategy_forge.engine.models import DeductionSession
    from strategy_forge.engine.orchestrator import DeductionOrchestrator

    store = _FakeStore()
    orch = DeductionOrchestrator(
        session=DeductionSession(id="s1", book_id="b1"),
        graph=_FakeGraph(), session_store=store, logger_fn=_noop_log)
    asyncio.run(orch._phase1_ontology())
    # 跳过生成但推进状态机（GRAPH_RUNNING）
    assert any(kw.get("status") == "graph_running" for _, kw in store.updates)


def test_phase2_book_materializes_assets(monkeypatch, tmp_path):
    from strategy_forge.core.config import config
    from strategy_forge.engine import preprocessor as pp_mod
    from strategy_forge.engine.models import DeductionSession
    from strategy_forge.engine.orchestrator import DeductionOrchestrator

    monkeypatch.setattr(config, "deduction_data_dir", tmp_path)
    book_dir = tmp_path / "books" / "b1"
    book_dir.mkdir(parents=True)
    (book_dir / "meta.json").write_text(json.dumps({
        "chapters": [{"index": 0, "title": "第一回", "number": 1,
                      "start": 0, "end": 100}],
        "entity_aliases": {"宋江": ["及时雨", "宋公明"]},
        "entity_frequencies": {"宋江": 900},
        "entity_chunk_coverage": {"宋江": 50},
        "total_chunks": 120,
        "chunk_table": "book_chunks_b1",
    }, ensure_ascii=False), encoding="utf-8")
    (book_dir / "intel.json").write_text(
        json.dumps({"intel": [{"name": "宋江", "aliases": ["及时雨"]}]}),
        encoding="utf-8")

    captured: dict = {}

    class _FakePP:
        def __init__(self, workspace_root, session_id):
            captured["sid"] = session_id

        def attach_chunk_table(self, name):
            captured["table"] = name
            return True

        def set_result(self, result):
            captured["result"] = result

    monkeypatch.setattr(pp_mod, "DeductionPreprocessor", _FakePP)

    store = _FakeStore()
    orch = DeductionOrchestrator(
        session=DeductionSession(id="s1", book_id="b1"),
        graph=_FakeGraph(), session_store=store, logger_fn=_noop_log)
    asyncio.run(orch._phase2_book())

    assert captured["sid"] == "s1"
    assert captured["table"] == "book_chunks_b1"
    result = captured["result"]
    assert result.entity_aliases == {"宋江": {"及时雨", "宋公明"}}
    assert result.entity_frequencies == {"宋江": 900}
    assert len(result.chapters) == 1
    # intel 载入
    assert orch._intel_list == [{"name": "宋江", "aliases": ["及时雨"]}]
    # 图谱计数写入会话
    assert orch.session.entity_count == 42
    assert orch.session.relation_count == 7
    assert any(kw.get("status") == "agents_running" for _, kw in store.updates)


# ── 断点续传抽取 ──

class _CountingClient:
    """记录每次调用并返回固定 payload 的假 LLM 客户端。"""

    def __init__(self):
        self.calls: list[str] = []

    async def chat_json(self, messages, system=None, **kwargs):
        self.calls.append(messages[0].content)
        return ('{"entities": [{"entity": "宋江", "type": "人物", '
                '"description": "及时雨"}], "relations": []}')


class _SimpleGraph:
    def __init__(self):
        self.entities: list[tuple] = []
        self.relations: list[tuple] = []

    def upsert_entity(self, eid, name, etype, desc=""):
        self.entities.append((eid, name, etype, desc))

    def upsert_relation(self, sid, tid, rel, weight=1.0, evidence=""):
        self.relations.append((sid, tid, rel, evidence))
        return True


_CHUNKS = [
    ChunkResult(index=0, content="第一回正文", token_estimate=5, source_pos=0),
    ChunkResult(index=1, content="第二回正文", token_estimate=5, source_pos=100),
]


def test_extract_resume_reuses_checkpoint():
    from strategy_forge.engine.graph_builder import _extract_from_chunks

    client = _CountingClient()
    graph = _SimpleGraph()
    ckpt: dict[int, tuple] = {}

    def _on_result(i, r):
        # 模拟"块 0 完成后中断"：只有块 0 的结果进检查点
        if r[2] == "ok" and i == 0:
            ckpt[i] = (r[0], r[1])

    asyncio.run(_extract_from_chunks(
        client=client, chunks=_CHUNKS, graph=graph, log_fn=_noop_log,
        entity_types=["人物"], relation_types=[], on_result=_on_result))
    assert len(client.calls) == 2
    assert len(ckpt) == 1  # 只有块 0 落盘（模拟中断）

    # 续传：块 0 命中检查点 → 只对块 1 调用 LLM
    client2 = _CountingClient()
    graph2 = _SimpleGraph()
    stats = asyncio.run(_extract_from_chunks(
        client=client2, chunks=_CHUNKS, graph=graph2, log_fn=_noop_log,
        entity_types=["人物"], relation_types=[], resume_results=ckpt))
    assert len(client2.calls) == 1
    assert stats["entities"] == 2  # 复用 1 + 新抽 1（聚合后写库 1 个实体）
    assert len(graph2.entities) == 1


def test_extract_cancel_raises_before_llm_call():
    from strategy_forge.engine.graph_builder import (
        ChunkExtractionCancelledError,
        _extract_from_chunks,
    )

    class _AlreadyCancelled:
        def is_set(self):
            return True

    client = _CountingClient()
    with pytest.raises(ChunkExtractionCancelledError):
        asyncio.run(_extract_from_chunks(
            client=client, chunks=_CHUNKS, graph=_SimpleGraph(),
            log_fn=_noop_log, entity_types=["人物"], relation_types=[],
            cancel_event=_AlreadyCancelled()))
    assert len(client.calls) == 0


def test_ingest_cancel_returns_pending_status(monkeypatch, tmp_path):
    """ingest_book 取消路径：状态回 pending（可重试续传），不抛异常。"""
    from strategy_forge.engine.book_ingest import ingest_book

    class _AlreadyCancelled:
        def is_set(self):
            return True

    class _MemStore:
        def __init__(self):
            self.rows: dict[str, dict] = {}

        def update(self, book_id, **kw):
            self.rows.setdefault(book_id, {}).update(kw)
            return self.rows[book_id]

        def get(self, book_id):
            return self.rows.get(book_id)

    store = _MemStore()
    result = asyncio.run(ingest_book(
        book_dir=tmp_path / "books" / "b1", store=store, book_id="b1",
        text="第一回 测试\n第二回 测试2\n", title="测试书",
        cancel_event=_AlreadyCancelled()))
    assert result == {"cancelled": True}
    assert store.rows["b1"]["status"] == "pending"
