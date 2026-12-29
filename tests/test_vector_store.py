"""sqlite-vec 向量存储回归测试（离线可跑，-m "not llm" 基线内）。

覆盖 LanceDB → sqlite-vec 替换的关键语义：
  - vec0 表生命周期（建表/存在性/维度解析/坐标列探测/删表含 FTS 镜像）
  - cosine KNN 距离约定（自匹配 0、正交 1，与 LanceDB _distance 一致）
  - exclude_event_types 子查询外滤（NOT IN 直接进 KNN 会破坏 vec0 解析器）
  - jieba FTS5 镜像的 CJK 词级检索（unicode61 默认分词 CJK 失效的对策）
  - RRF 混合融合排序
  - 指令扫描（无 MATCH 辅助列过滤）
  - 持久化重开 / 非法表名拒绝 / 默认值填充
"""
from __future__ import annotations

import pytest

from strategy_forge.storage.vector_store import (
    CHUNK_COLUMNS,
    EVENT_COLUMNS,
    VecStore,
    _fts_query_expr,
)

DIM = 8


def _v(unit: int) -> list[float]:
    """第 unit 个基向量（单位向量，cosine 距离可控）。"""
    vec = [0.0] * DIM
    vec[unit % DIM] = 1.0
    return vec


@pytest.fixture()
def store():
    s = VecStore(":memory:")
    s.create_chunks_table("t_chunks", dim=DIM)
    s.create_events_table("t_events", dim=DIM)
    yield s
    s.close()


def _add_chunks(s: VecStore, rows: list[tuple[str, list[float], str]]):
    s.add_chunk_rows("t_chunks", [
        {"id": i, "vector": v, "content": c, "session_id": "s1",
         "chunk_index": n, "source_pos": n * 100, "chapter_index": 0,
         "chapter_title": "第一回"}
        for n, (i, v, c) in enumerate(rows)])


def _add_events(s: VecStore, rows: list[dict], table: str = "t_events"):
    for n, r in enumerate(rows):
        r.setdefault("event_id", f"e{n}")
        r.setdefault("agent_id", "a1")
        r.setdefault("session_id", "s1")
        r.setdefault("visibility", "public")
        r.setdefault("participants", "")
        s.add_event_row(table, r)


# ── 表生命周期 ──

def test_lifecycle_exists_dim_coords_count(store):
    assert store.table_exists("t_chunks") and store.table_exists("t_events")
    assert not store.table_exists("t_nope")
    assert store.dim_of("t_chunks") == DIM
    assert store.dim_of("t_nope") == 0
    assert store.has_coords("t_chunks") is True
    assert store.has_fts("t_chunks") is False
    _add_chunks(store, [("c1", _v(0), "宋江私放晁盖")])
    assert store.row_count("t_chunks") == 1
    assert store.row_count("t_nope") == 0  # 不存在 → 0（幂等守卫）


def test_drop_table_removes_fts_mirror(store):
    _add_chunks(store, [("c1", _v(0), "文本")])
    store.build_fts("t_chunks")
    assert store.has_fts("t_chunks") is True
    store.drop_table("t_chunks")
    assert store.table_exists("t_chunks") is False
    assert store.has_fts("t_chunks") is False
    # 幂等：重复删不报错
    store.drop_table("t_chunks")


def test_invalid_table_name_rejected(store):
    with pytest.raises(ValueError):
        store.drop_table("bad; DROP TABLE t_chunks--")
    with pytest.raises(ValueError):
        store.vector_search("t_chunks; --", _v(0), 3)


# ── KNN 语义 ──

def test_knn_cosine_distance_convention(store):
    """cosine distance = 1 - cos_sim：自匹配 0、正交 1（LanceDB 同约定）。"""
    _add_chunks(store, [
        ("c0", _v(0), "零号"), ("c1", _v(1), "壹号"), ("c2", _v(2), "贰号")])
    rows = store.vector_search("t_chunks", _v(0), 3)
    assert rows[0]["id"] == "c0", "自匹配最近"
    dists = [r["_distance"] for r in rows]
    assert dists == sorted(dists), "距离升序返回"
    assert rows[0]["_distance"] == pytest.approx(0.0, abs=1e-5)
    # c1/c2 均与查询正交（距离 1.0，平局次序不定）
    assert all(d == pytest.approx(1.0, abs=1e-5) for d in dists[1:])


def test_vector_search_exclude_event_types(store):
    """exclude 走子查询外滤（NOT IN 直进 KNN 会触发 vec0 解析错误）。"""
    _add_events(store, [
        {"vector": _v(0), "content": "指令", "event_type": "immutable_goal",
         "priority": 0.9, "round_number": 0},
        {"vector": _v(1), "content": "事件A", "event_type": "simulation",
         "priority": 0.3, "round_number": 1},
        {"vector": _v(2), "content": "事件B", "event_type": "user_intervention",
         "priority": 0.0, "round_number": 2},
        {"vector": _v(3), "content": "事件C", "event_type": "simulation",
         "priority": 0.3, "round_number": 3},
    ])
    rows = store.vector_search("t_events", _v(0), 10,
                               exclude_event_types=("immutable_goal",
                                                    "user_intervention"))
    types = {r["event_type"] for r in rows}
    assert types == {"simulation"}, f"目标/干预必须被排除: {rows}"
    assert {r["content"] for r in rows} == {"事件A", "事件C"}


def test_scan_rows_directives(store):
    _add_events(store, [
        {"vector": _v(0), "content": "高优先", "event_type": "simulation",
         "priority": 0.95, "round_number": 1},
        {"vector": _v(1), "content": "普通", "event_type": "simulation",
         "priority": 0.3, "round_number": 1},
        {"vector": _v(2), "content": "干预", "event_type": "user_intervention",
         "priority": 0.0, "round_number": 2},
    ])
    rows = store.scan_rows(
        "t_events",
        "priority >= 0.9 OR event_type IN ('user_intervention', 'immutable_goal')",
        limit=100)
    assert {r["content"] for r in rows} == {"高优先", "干预"}


# ── FTS / 混合检索 ──

def test_fts_cjk_jieba_mirror(store):
    """jieba 分词镜像恢复 CJK 词级检索（unicode61 默认分词下"事件"命不中
    "普通事件"——替换 LanceDB FTS 的关键对策）。"""
    _add_chunks(store, [
        ("c1", _v(0), "普通事件记录"),
        ("c2", _v(1), "宋江私放晁盖"),
        ("c3", _v(2), "军情事件汇总"),
    ])
    store.build_fts("t_chunks")
    assert store.has_fts("t_chunks") is True
    rows = store.fts_search("t_chunks", "事件", 5)
    contents = {r["content"] for r in rows}
    assert contents == {"普通事件记录", "军情事件汇总"}
    # bm25 升序（相关度降序）——两行同词，顺序稳定即可
    assert rows


def test_fts_query_without_mirror_returns_empty(store):
    _add_chunks(store, [("c1", _v(0), "文本")])
    assert store.fts_search("t_chunks", "文本", 5) == []


def test_fts_query_nasty_input_safe(store):
    """恶意/含引号分号注释符的查询不得触发 FTS5 语法错误或注入。"""
    _add_chunks(store, [("c1", _v(0), "正常文本")])
    store.build_fts("t_chunks")
    for q in ['他说:"好" OR 删除; --', '"""', "'; DROP TABLE t_chunks--",
              '。。。？？？']:
        rows = store.fts_search("t_chunks", q, 5)  # 不得抛异常
        assert isinstance(rows, list)
    assert store.table_exists("t_chunks"), "表不得被注入破坏"
    assert _fts_query_expr("。。。？？？") == ""  # 无有效 token → 跳过 FTS 路


def test_hybrid_search_rrf_fusion(store):
    """向量+FTS 两路 RRF 融合：双路命中项排在单路命中项之前。"""
    _add_chunks(store, [
        # c1: 向量最近(0) + FTS 命中 → 融合第一（两路任一次序下严格胜出）
        ("c1", _v(0), "宋江 晁盖 事件"),
        # c2: 向量中(1.0) + FTS 未命中
        ("c2", _v(1), "林冲 风雪山神庙"),
        # c3: 向量最远(1.707，反向对角) + FTS 命中
        ("c3", [-0.7071, -0.7071, 0, 0, 0, 0, 0, 0], "朝堂 事件 议论"),
    ])
    store.build_fts("t_chunks")
    rows = store.hybrid_search("t_chunks", _v(0), "事件", 3)
    ids = [r["id"] for r in rows]
    assert ids[0] == "c1", f"双路命中应排第一: {ids}"
    assert set(ids) == {"c1", "c2", "c3"}
    # 融合行携带 _distance（向量路命中者有真实距离）
    c1 = next(r for r in rows if r["id"] == "c1")
    assert c1["_distance"] == pytest.approx(0.0, abs=1e-5)


def test_fts_search_with_exclusion(store):
    """FTS + event_type 排除过滤。回归：NOT IN 与 LIMIT 占位符序错位
    （k 绑进 NOT IN → TEXT/INTEGER datatype mismatch）曾被 E2E 回放捕获。"""
    _add_events(store, [
        {"vector": _v(0), "content": "事件Alpha 情报交易", "event_type": "simulation",
         "priority": 0.3, "round_number": 1},
        {"vector": _v(1), "content": "目标Beta 情报交易", "event_type": "immutable_goal",
         "priority": 0.9, "round_number": 0},
        {"vector": _v(2), "content": "干预Gamma 情报交易", "event_type": "user_intervention",
         "priority": 0.0, "round_number": 2},
        {"vector": _v(3), "content": "事件Delta 情报交易", "event_type": "simulation",
         "priority": 0.3, "round_number": 3},
    ])
    store.build_fts("t_events")
    rows = store.fts_search("t_events", "情报交易", 10,
                            exclude_event_types=("immutable_goal",
                                                 "user_intervention"))
    types = {r["event_type"] for r in rows}
    assert types == {"simulation"}, f"指令类必须被排除: {rows}"
    assert {r["content"] for r in rows} == {"事件Alpha 情报交易",
                                            "事件Delta 情报交易"}


def test_hybrid_search_events_with_exclusion(store):
    """事件记忆混合检索生产路径（retrieve_dynamic_events hybrid）：
    向量+FTS 双路均带排除过滤，不得抛异常/泄漏指令类。"""
    _add_events(store, [
        {"vector": _v(0), "content": "事件Alpha 情报交易", "event_type": "simulation",
         "priority": 0.3, "round_number": 1},
        {"vector": _v(1), "content": "目标Beta 情报交易", "event_type": "immutable_goal",
         "priority": 0.9, "round_number": 0},
        {"vector": _v(2), "content": "干预Gamma 情报交易", "event_type": "user_intervention",
         "priority": 0.0, "round_number": 2},
        {"vector": _v(3), "content": "事件Delta 情报交易", "event_type": "simulation",
         "priority": 0.3, "round_number": 3},
    ])
    store.build_fts("t_events")
    rows = store.hybrid_search("t_events", _v(0), "情报交易", 6,
                               exclude_event_types=("immutable_goal",
                                                    "user_intervention"))
    types = {r["event_type"] for r in rows}
    assert types == {"simulation"}, f"混合检索不得泄漏指令类: {rows}"
    assert len(rows) == 2


def test_hybrid_search_degrades_to_vector_without_fts(store):
    _add_chunks(store, [("c1", _v(0), "文本一"), ("c2", _v(1), "文本二")])
    rows = store.hybrid_search("t_chunks", _v(0), "文本", 5)  # 无 FTS 镜像
    assert [r["id"] for r in rows] == ["c1", "c2"]


# ── 写入/读取/持久化 ──

def test_event_row_defaults_and_all_rows(store):
    store.add_event_row("t_events", {"vector": _v(0), "content": "最小行"})
    rows = store.all_rows("t_events")
    assert len(rows) == 1
    r = rows[0]
    assert r["priority"] == 0.5  # 默认优先级
    assert r["visibility"] == ""  # None → 空串（TEXT 列）
    assert r["content"] == "最小行"
    assert set(CHUNK_COLUMNS) & {"vector", "content"} == {"vector", "content"}
    assert "priority" in EVENT_COLUMNS


def test_persistence_reopen(tmp_path):
    db = tmp_path / "vs.db"
    s1 = VecStore(db)
    s1.create_chunks_table("t_chunks", dim=DIM)
    _add_chunks(s1, [("c1", _v(0), "持久化文本")])
    s1.close()

    s2 = VecStore(db)
    try:
        assert s2.table_exists("t_chunks")
        assert s2.dim_of("t_chunks") == DIM
        assert s2.row_count("t_chunks") == 1
        rows = s2.vector_search("t_chunks", _v(0), 1)
        assert rows[0]["content"] == "持久化文本"
    finally:
        s2.close()


def test_attached_table_schema_recognition(tmp_path):
    """attach 场景：新连接（无建表登记）按表名前缀识别 schema。"""
    db = tmp_path / "vs2.db"
    s1 = VecStore(db)
    s1.create_events_table("deduction_events_b1", dim=DIM)
    _add_events(s1, [{"vector": _v(0), "content": "跨连接行",
                      "event_type": "simulation", "priority": 0.3,
                      "round_number": 1}], table="deduction_events_b1")
    s1.close()

    s2 = VecStore(db)  # 未登记 schema——按名识别
    try:
        rows = s2.scan_rows("deduction_events_b1", "priority >= 0", limit=10)
        assert rows and rows[0]["content"] == "跨连接行"
        assert s2._cols("deduction_events_b1") == EVENT_COLUMNS
        assert s2._cols("book_chunks_b1") == CHUNK_COLUMNS
    finally:
        s2.close()


def test_closed_store_raises():
    s = VecStore(":memory:")
    s.close()
    with pytest.raises(RuntimeError):
        s.table_exists("anything")
    # close 幂等
    s.close()
