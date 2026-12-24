"""P3 反事实推演测试：分支点 T0 解析 / 证据视界（preprocessor 召回过滤、
注册中心未来实体剔除、模拟器关系边过滤）/ T0 种子源截断。

全部离线：LanceDB 用真实本地库（嵌入 monkeypatch），LLM 不触发
（build_registry 空 source_material 走 _dedup_fallback 离线路径）。
"""
import asyncio
import json

from strategy_forge.storage.graph_store import GraphProvenance

# ── 测试基建 ────────────────────────────────────────────────────────────────


class _FakeStore:
    def __init__(self, cfg=None):
        self.cfg = cfg or {}
        self.updates: list[tuple] = []

    def update(self, sid, **kw):
        self.updates.append((sid, kw))
        return {"id": sid, **kw}

    def get(self, sid):
        return {"id": sid, "config_json": self.cfg}


class _RegistryGraph:
    """build_registry 用的假图：query() 返回实体行 + 真实 GraphProvenance。"""
    NODE_TABLE = "Entity"

    def __init__(self, rows, prov):
        self._rows = rows
        self.provenance = prov

    def query(self, cypher, params=None):
        return self._rows


def _noop_log(phase, msg):
    pass


_THREE_CHAPTERS = (
    "第一回 张天师祈禳瘟疫\n宋江怒杀阎婆惜，晁盖上梁山落草。\n\n"
    "第二回 王教头私走延安府\n高俅得势，林冲受欺，风雪山神庙。\n\n"
    "第三回 史大郎夜走华阴县\n鲁提辖拳打镇关西，五台山文殊院出家。\n"
)


# ── A. GraphProvenance 未来实体/关系查询 ────────────────────────────────────

def test_provenance_future_queries(tmp_path):
    prov = GraphProvenance(tmp_path / "provenance.json")
    prov.record_entity("k1", chapter_index=0, first_pos=10, description="早期")
    prov.record_entity("k2", chapter_index=5, first_pos=500, description="后期")
    prov.record_entity("k3", chapter_index=-1, first_pos=-1)  # 无坐标
    prov.record_relation("k1", "k2", "结义", chapter_index=0, first_pos=10)
    prov.record_relation("k1", "k3", "未知", chapter_index=-1, first_pos=-1)

    # T0 边界 100：k2（first_pos=500）是未来实体；k1/k3 保守保留
    assert prov.entities_first_after(100) == {"k2"}
    assert prov.entities_first_after(1000) == set()
    # 关系：k1-k2 结义（pos=10）在视界内；k1-k3 无坐标保守保留
    assert prov.relations_first_after(100) == set()
    prov.record_relation("k2", "k3", "背叛", chapter_index=9, first_pos=900)
    assert prov.relations_first_after(100) == {("k2", "k3", "背叛")}
    assert ("k1", "k3", "未知") not in prov.relations_first_after(100)


# ── B. preprocessor 证据视界（真实 LanceDB，嵌入 monkeypatch） ──────────────

def _make_pp_with_chunks(monkeypatch, tmp_path, with_coords=True):
    """构造带坐标 chunk 表的 preprocessor（dim=4，全部向量同向→相似度并列）。"""
    from strategy_forge.core.config import config
    from strategy_forge.engine.preprocessor import DeductionPreprocessor

    monkeypatch.setattr(config, "deduction_data_dir", tmp_path)
    pp = DeductionPreprocessor(workspace_root=tmp_path, session_id="s1")
    pp._init_lancedb()
    import pyarrow as pa
    schema_fields = [
        pa.field("id", pa.string()),
        pa.field("vector", pa.list_(pa.float32(), 4)),
        pa.field("content", pa.string()),
        pa.field("session_id", pa.string()),
        pa.field("chunk_index", pa.int64()),
        pa.field("source_pos", pa.int64()),
    ]
    if with_coords:
        schema_fields += [pa.field("chapter_index", pa.int64()),
                          pa.field("chapter_title", pa.string())]
    pp._table = pp._db.create_table(
        pp.table_name, schema=pa.schema(schema_fields), mode="overwrite")
    pp._dim = 4
    pp._table_has_coords = with_coords
    rows = []
    # (content, chapter_index)：ch0/ch1 在视界内，ch5 未来，-1 未标注
    for i, (content, ci) in enumerate([
            ("第一回内容：宋江怒杀阎婆惜", 0),
            ("第二回内容：林冲风雪山神庙", 1),
            ("第五回内容： future 招安大事", 5),
            ("未标注坐标的块", -1)]):
        row = {"id": f"c{i}", "vector": [1.0, 0.0, 0.0, 0.0],
               "content": content, "session_id": "s1",
               "chunk_index": i, "source_pos": i * 10}
        if with_coords:
            row["chapter_index"] = ci
            row["chapter_title"] = f"第{ci}回" if ci >= 0 else ""
        rows.append(row)
    pp._table.add(rows)
    # 嵌入离线化：固定查询向量（与所有行同向 → 相似度并列，过滤成为唯一变量）
    pp._sync_embed_single = lambda text: [1.0, 0.0, 0.0, 0.0]
    return pp


def test_retrieve_horizon_excludes_future_chunks(monkeypatch, tmp_path):
    pp = _make_pp_with_chunks(monkeypatch, tmp_path)
    # 无视界：4 块全召回
    assert len(pp.retrieve_for_entity("宋江", top_k=10)) == 4
    # 视界=1（第二回）：ch5 未来块被剔除，未标注块保守保留
    pp.set_evidence_horizon(1)
    results = pp.retrieve_for_entity("宋江", top_k=10)
    assert len(results) == 3
    joined = "".join(results)
    assert "招安大事" not in joined
    assert "第一回内容" in joined and "第二回内容" in joined and "未标注坐标" in joined


def test_retrieve_horizon_cache_isolated(monkeypatch, tmp_path):
    pp = _make_pp_with_chunks(monkeypatch, tmp_path)
    pp.set_evidence_horizon(1)
    r1 = pp.retrieve_for_entity("宋江", top_k=10)
    # 同视界二次调用 → 缓存命中
    pp.retrieve_for_entity("宋江", top_k=10)
    assert pp.recall_cache_hits >= 1
    # 换视界 → 缓存键不同，结果放宽（不得复用旧视界的缓存）
    pp.set_evidence_horizon(5)
    r2 = pp.retrieve_for_entity("宋江", top_k=10)
    assert len(r2) == 4 and len(r1) == 3


def test_retrieve_horizon_legacy_table_unaffected(monkeypatch, tmp_path):
    """旧表无坐标列：视界不生效（召回不降级），_table_has_coords=False。"""
    pp = _make_pp_with_chunks(monkeypatch, tmp_path, with_coords=False)
    pp.set_evidence_horizon(0)
    assert len(pp.retrieve_for_entity("宋江", top_k=10)) == 4


def test_retrieve_horizon_pushdown_and_postfilter(monkeypatch, tmp_path):
    """where 下推真实生效（LanceDB 标量过滤），且 Python 侧兜底一致。"""
    pp = _make_pp_with_chunks(monkeypatch, tmp_path)
    pp.set_evidence_horizon(0)
    # 直接验证下推表达式被构造且查询可执行
    where = "chapter_index < 0 OR chapter_index <= 0"
    q = pp._table.search([1.0, 0.0, 0.0, 0.0]).metric("cosine").where(where)
    rows = q.limit(10).to_list()
    cis = {r.get("chapter_index") for r in rows}
    assert 5 not in cis and 1 not in cis
    assert cis <= {0, -1}
    # retrieve_for_entity 同语义
    results = pp.retrieve_for_entity("宋江", top_k=10)
    assert len(results) == 2  # ch0 + 未标注块


# ── C. build_registry 证据视界过滤（离线 dedup 路径） ───────────────────────

def test_registry_excludes_future_entities_and_truncates_descriptions(tmp_path):
    from strategy_forge.engine.entity_registry import build_registry

    prov = GraphProvenance(tmp_path / "provenance.json")
    # 宋江：ch0 与 ch5 两个描述切面（视界外切面必须被截断）
    prov.record_entity("k1", chapter_index=0, first_pos=10, description="及时雨，郓城押司")
    prov.record_entity("k1", chapter_index=5, first_pos=600, description="公明哥哥，梁山之主（未来）")
    prov.record_entity("k2", chapter_index=1, first_pos=100, description="阮氏三雄")
    prov.record_entity("k9", chapter_index=8, first_pos=800, description="未来登场人物")
    rows = [
        ["k1", "宋江", "人物", "及时雨，郓城押司"],
        ["k2", "阮小七", "人物", "阮氏三雄"],
        ["k9", "未来登场人物", "人物", "未来登场人物"],
    ]
    graph = _RegistryGraph(rows, prov)
    reg = asyncio.run(build_registry(
        graph, source_material="",
        evidence_boundary_pos=500, evidence_boundary_chapter=4))

    # T0（pos=500）后首现的 k9 整体剔除——不成为博弈者
    assert "未来登场人物" not in reg.entities
    assert {e.name for e in reg.get_kept()} >= {"宋江", "阮小七"} or \
          {"宋江", "阮小七"} <= set(reg.entities)
    # 宋江描述截断到视界内切面（ch0 ≤ 4），未来切面（ch5）不得出现
    song = reg.entities["宋江"]
    assert "及时雨" in song.rich_description
    assert "梁山之主" not in song.rich_description


def test_registry_without_horizon_keeps_all(tmp_path):
    from strategy_forge.engine.entity_registry import build_registry

    prov = GraphProvenance(tmp_path / "provenance.json")
    prov.record_entity("k9", chapter_index=8, first_pos=800, description="未来")
    rows = [["k9", "未来登场人物", "人物", "未来"]]
    reg = asyncio.run(build_registry(_RegistryGraph(rows, prov), source_material=""))
    assert "未来登场人物" in reg.entities


# ── D. 模拟器关系播种过滤 T0 后的边 ─────────────────────────────────────────

def test_relationship_context_filters_future_edges(tmp_path):
    from strategy_forge.engine.models import DeductionAgentProfile
    from strategy_forge.engine.simulator import SimulationEngine

    prov = GraphProvenance(tmp_path / "provenance.json")
    prov.record_relation("a1", "b1", "同盟", chapter_index=0, first_pos=10)
    prov.record_relation("a1", "c1", "敌对", chapter_index=9, first_pos=500)
    # d1 无溯源记录 → 保守保留

    class _FakeRelGraph:
        NODE_TABLE = "Entity"

        def __init__(self):
            self.provenance = prov

        def get_entity_neighbors(self, entity_id, max_depth=1):
            if entity_id != "a1":
                return {"neighbors": [], "extended": []}
            return {"neighbors": [
                {"relation": "同盟", "weight": 1.0, "id": "b1", "name": "李逵", "type": "人物"},
                {"relation": "敌对", "weight": 1.0, "id": "c1", "name": "高俅", "type": "人物"},
                {"relation": "盟", "weight": 1.0, "id": "d1", "name": "无溯人物", "type": "人物"},
            ], "extended": []}

    class _StubReasoner:
        def __init__(self):
            self.seeded = []

        def seed_trust(self, eid, allies, foes):
            self.seeded.append((eid, list(allies), list(foes)))

    agent = DeductionAgentProfile(entity_id="a1", name="宋江", persona="",
                                  background="", goals=[], entity_type="人物")
    engine = SimulationEngine.__new__(SimulationEngine)
    engine.graph = _FakeRelGraph()
    engine.agents = [agent]
    engine._log = _noop_log
    engine._rel_context = {}
    engine.reasoner = _StubReasoner()
    engine._states = {}
    engine._evidence_boundary_pos = 100  # T0 边界

    engine._build_relationship_context()
    ctx = engine._rel_context["a1"]
    # 视界内：李逵（同盟 pos=10）+ 无溯人物（盟，保守保留）
    assert "李逵" in ctx["allies"]
    assert "无溯人物" in ctx["allies"]
    # 视界外：高俅（敌对 pos=500）被剔除——智能体不得预知未来对手
    assert "高俅" not in ctx["opponents"]
    assert engine.reasoner.seeded == [("a1", ["李逵", "无溯人物"], [])]


def test_relationship_context_without_horizon_keeps_all(tmp_path):
    """无视界（_evidence_boundary_pos=None）：旧行为不变。"""
    from strategy_forge.engine.models import DeductionAgentProfile
    from strategy_forge.engine.simulator import SimulationEngine

    class _FakeRelGraph:
        NODE_TABLE = "Entity"
        provenance = GraphProvenance(tmp_path / "p.json")

        def get_entity_neighbors(self, entity_id, max_depth=1):
            return {"neighbors": [
                {"relation": "敌对", "weight": 1.0, "id": "c1", "name": "高俅", "type": "人物"},
            ], "extended": []}

    class _StubReasoner:
        def seed_trust(self, *a, **k):
            pass

    agent = DeductionAgentProfile(entity_id="a1", name="宋江", persona="",
                                  background="", goals=[], entity_type="人物")
    engine = SimulationEngine.__new__(SimulationEngine)
    engine.graph = _FakeRelGraph()
    engine.agents = [agent]
    engine._log = _noop_log
    engine._rel_context = {}
    engine.reasoner = _StubReasoner()
    engine._states = {}
    engine._evidence_boundary_pos = None

    engine._build_relationship_context()
    assert "高俅" in engine._rel_context["a1"]["opponents"]


# ── E. orchestrator T0 解析 ─────────────────────────────────────────────────

def _make_orchestrator(session, cfg=None):
    from strategy_forge.engine.orchestrator import DeductionOrchestrator

    return DeductionOrchestrator(
        session=session, graph=None,
        session_store=_FakeStore(cfg), logger_fn=_noop_log)


def test_resolve_horizon_normal_mode_from_source():
    from strategy_forge.engine.models import DeductionSession

    orch = _make_orchestrator(
        DeductionSession(id="s1", source_material=_THREE_CHAPTERS),
        cfg={"branch_point": "第二回", "counterfactual": "林冲上梁山后不接受招安"})
    orch._resolve_evidence_horizon({"branch_point": "第二回",
                                    "counterfactual": "林冲上梁山后不接受招安"})
    # 分支=第二回（index 1）→ 视界边界=第一回（index 0），位置=第二回起始
    assert orch._branch_chapter_obj is not None
    assert orch._branch_chapter_obj.index == 1
    assert orch._boundary_chapter == 0
    assert orch._boundary_pos == orch._branch_chapter_obj.start
    assert orch._boundary_pos == _THREE_CHAPTERS.index("第二回")
    assert orch._counterfactual == "林冲上梁山后不接受招安"


def test_resolve_horizon_sets_preprocessor_horizon():
    from strategy_forge.engine.models import DeductionSession
    from strategy_forge.engine.preprocessor import PreprocessResult

    class _FakePP:
        def __init__(self):
            self.result = PreprocessResult(
                session_id="s1", chunks=[], high_freq_entities={},
                low_freq_entities={}, chapters=[
                    {"index": 0, "title": "第一回", "number": 1, "start": 0, "end": 50},
                    {"index": 1, "title": "第二回", "number": 2, "start": 50, "end": 120},
                    {"index": 2, "title": "第三回", "number": 3, "start": 120, "end": 200},
                ])
            self._table_has_coords = True
            self.horizon_calls: list[int] = []

        def set_evidence_horizon(self, ch):
            self.horizon_calls.append(ch)

    orch = _make_orchestrator(
        DeductionSession(id="s1", source_material="x" * 500), cfg=None)
    orch._preprocessor = _FakePP()
    orch._resolve_evidence_horizon({"branch_point": {"number": 3}})
    # 分支=第三回（index 2）→ 视界=2-1=1
    assert orch._branch_chapter_obj is not None
    assert orch._branch_chapter_obj.index == 2
    assert orch._preprocessor.horizon_calls == [1]


def test_resolve_horizon_unresolvable_degrades():
    from strategy_forge.engine.models import DeductionSession

    orch = _make_orchestrator(
        DeductionSession(id="s1", source_material=_THREE_CHAPTERS), cfg=None)
    orch._resolve_evidence_horizon({"branch_point": "第九十九回",
                                    "counterfactual": "假设"})
    assert orch._branch_chapter_obj is None  # 降级为全文模式
    assert orch._boundary_pos == -1
    assert orch._counterfactual == "假设"  # 假设仍保留（可单独注入）


def test_resolve_horizon_counterfactual_only_no_branch():
    """只有反事实假设、无分支点：假设生效，视界不设。"""
    from strategy_forge.engine.models import DeductionSession

    orch = _make_orchestrator(
        DeductionSession(id="s1", source_material=_THREE_CHAPTERS), cfg=None)
    orch._resolve_evidence_horizon({"counterfactual": "宋江不接受招安"})
    assert orch._counterfactual == "宋江不接受招安"
    assert orch._branch_chapter_obj is None


def test_resolve_horizon_book_mode_from_meta(monkeypatch, tmp_path):
    from strategy_forge.core.config import config
    from strategy_forge.engine.models import DeductionSession

    monkeypatch.setattr(config, "deduction_data_dir", tmp_path)
    book_dir = tmp_path / "books" / "b1"
    book_dir.mkdir(parents=True)
    (book_dir / "meta.json").write_text(json.dumps({
        "chapters": [
            {"index": 0, "title": "第一回", "number": 1, "start": 0, "end": 100},
            {"index": 1, "title": "第八十二回", "number": 82, "start": 100, "end": 300},
        ],
    }, ensure_ascii=False), encoding="utf-8")

    orch = _make_orchestrator(
        DeductionSession(id="s1", book_id="b1"), cfg=None)
    orch._resolve_evidence_horizon({"branch_point": {"number": 82}})
    assert orch._branch_chapter_obj is not None
    assert orch._branch_chapter_obj.index == 1
    assert orch._boundary_chapter == 0
    assert orch._boundary_pos == 100


def test_resolve_horizon_no_chapters_degrades():
    """无章节结构文本：分支点无法解析 → 降级全文模式（不阻断）。"""
    from strategy_forge.engine.models import DeductionSession

    orch = _make_orchestrator(
        DeductionSession(id="s1", source_material="一段没有任何章节标记的短文"),
        cfg=None)
    orch._resolve_evidence_horizon({"branch_point": "第一回", "counterfactual": "x"})
    assert orch._branch_chapter_obj is None
    assert orch._counterfactual == "x"


# ── F. T0 视界内源文本 ──────────────────────────────────────────────────────

def test_t0_limited_source_normal_mode():
    from strategy_forge.engine.models import DeductionSession

    orch = _make_orchestrator(
        DeductionSession(id="s1", source_material=_THREE_CHAPTERS), cfg=None)
    # 无视界：原样返回
    assert orch._t0_limited_source() == _THREE_CHAPTERS
    orch._boundary_pos = _THREE_CHAPTERS.index("第三回")
    assert orch._t0_limited_source() == _THREE_CHAPTERS[:orch._boundary_pos]
    assert "第三回" not in orch._t0_limited_source()


def test_t0_limited_source_book_mode(monkeypatch, tmp_path):
    from strategy_forge.core.config import config
    from strategy_forge.engine.models import DeductionSession

    monkeypatch.setattr(config, "deduction_data_dir", tmp_path)
    book_dir = tmp_path / "books" / "b1"
    book_dir.mkdir(parents=True)
    full = "第一回正文" + "第二回正文" + "第三回正文"
    (book_dir / "source.txt").write_text(full, encoding="utf-8")

    orch = _make_orchestrator(
        DeductionSession(id="s1", book_id="b1"), cfg=None)
    # 书籍模式 source_material 为空 → 从资产读取；无视界时全文
    assert orch._t0_limited_source() == full
    orch._boundary_pos = full.index("第三回")
    limited = orch._t0_limited_source()
    assert limited == full[:orch._boundary_pos]
    assert "第三回" not in limited
