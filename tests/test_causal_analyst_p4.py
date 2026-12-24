"""P4 反事实差分分析测试：报告检索（无视界）/ 分析器规范化与降级 /
故事因果 sidecar / phase5 接线。全部离线（LLM 客户端桩替换）。
"""
import asyncio
import json
from types import SimpleNamespace

# ── A. retrieve_for_report 无视证据视界（分析师专属） ───────────────────────


def _make_pp(monkeypatch, tmp_path):
    """真实 LanceDB 表（带 chapter_index 列），嵌入 monkeypatch 离线化。"""
    import pyarrow as pa

    from strategy_forge.core.config import config
    from strategy_forge.engine.preprocessor import DeductionPreprocessor

    monkeypatch.setattr(config, "deduction_data_dir", tmp_path)
    pp = DeductionPreprocessor(workspace_root=tmp_path, session_id="s1")
    pp._init_lancedb()
    schema = pa.schema([
        pa.field("id", pa.string()),
        pa.field("vector", pa.list_(pa.float32(), 4)),
        pa.field("content", pa.string()),
        pa.field("session_id", pa.string()),
        pa.field("chunk_index", pa.int64()),
        pa.field("source_pos", pa.int64()),
        pa.field("chapter_index", pa.int64()),
        pa.field("chapter_title", pa.string()),
    ])
    pp._table = pp._db.create_table(pp.table_name, schema=schema,
                                    mode="overwrite")
    pp._dim = 4
    pp._table_has_coords = True
    pp._table.add([
        {"id": "c0", "vector": [1.0, 0, 0, 0], "content": "第八十二回 宋江受招安",
         "session_id": "s1", "chunk_index": 0, "source_pos": 0,
         "chapter_index": 1, "chapter_title": "第八十二回"},
        {"id": "c1", "vector": [1.0, 0, 0, 0], "content": "第八十三回 梁山泊四征方腊",
         "session_id": "s1", "chunk_index": 1, "source_pos": 100,
         "chapter_index": 2, "chapter_title": "第八十三回"},
    ])
    pp._sync_embed_single = lambda text: [1.0, 0, 0, 0]
    return pp


def test_retrieve_for_report_bypasses_horizon(monkeypatch, tmp_path):
    pp = _make_pp(monkeypatch, tmp_path)
    pp.set_evidence_horizon(0)  # T0=第82回(index 1) → 视界=0
    # 智能体视角：视界外（chapter_index>0）的未来块全被剔除
    assert pp.retrieve_for_entity("宋江", top_k=5) == []
    # 分析师视角：正典未来可见（构建基线的材料）
    frags = pp.retrieve_for_report("宋江受招安", top_k=5)
    assert len(frags) == 2
    assert any("受招安" in f for f in frags)
    # 无 query / 无表 → 空（防御）
    assert pp.retrieve_for_report("") == []


# ── B. 分析器：规范化 / 降级 / 短路 ─────────────────────────────────────────

class _FakeClient:
    def __init__(self, content=None, exc=None):
        self._content = content
        self._exc = exc
        self.calls: list[tuple] = []

    async def chat(self, messages, system="", **kw):
        self.calls.append((messages, system, kw))
        if self._exc is not None:
            raise self._exc
        return SimpleNamespace(content=self._content)


_LLM_JSON = json.dumps({
    "canon_baseline_summary": "原史：受招安后四征方腊，结局悲剧。",
    "divergences": [
        {"round": 1, "actor": "宋江", "action": "拒绝招安，改走攻东京路线",
         "canon_counterpart": "接受招安", "impact": "high"},
        {"round": "x", "actor": "", "action": "", "canon_counterpart": "",
         "impact": "bogus"},
    ],
    "causal_chain": [
        {"cause": "拒绝招安", "effect": "梁山保有独立武装", "confidence": 1.7,
         "note": ""},
        {"cause": "", "effect": "缺原因应被丢弃", "confidence": 0.5},
    ],
    "canon_events_affected": [
        {"canon_event": "四征方腊", "outcome": "unlikely_to_happen",
         "reason": "战略方向改变", "confidence": 0.9},
        {"canon_event": "某原史事件", "outcome": "BOGUS", "reason": "枚举外"},
    ],
    "new_timeline": ["宋江立『打政府』路线"],
    "outcome_summary": "反事实世界：梁山不受招安，原史悲剧结局未发生。",
}, ensure_ascii=False)


class _FakePP:
    """preprocessor 桩：retrieve_for_report 固定片段 + result.chapters。"""

    def __init__(self):
        self.result = SimpleNamespace(chapters=[
            {"index": 0, "title": "第八十一回", "number": 81, "start": 0, "end": 50},
            {"index": 1, "title": "第八十二回", "number": 82, "start": 50, "end": 120},
            {"index": 2, "title": "第八十三回", "number": 83, "start": 120, "end": 200},
        ])

    def retrieve_for_report(self, q, top_k=8):
        return ["第八十二回 宋江受招安", "第八十三回 梁山泊四征方腊"]


def test_analyst_normalizes_and_clamps():
    from strategy_forge.engine.causal_analyst import analyze_counterfactual_diff

    client = _FakeClient(content=_LLM_JSON)
    diff = asyncio.run(analyze_counterfactual_diff(
        hypothesis="宋江不接受招安", branch_title="第八十二回",
        branch_chapter_index=1, rounds=[], agents=[],
        preprocessor=_FakePP(), client=client))
    assert diff["degraded"] is False
    assert diff["canon_fragments_count"] == 2
    # divergences：round="x" 且 action/canon 全空的坏条目被丢弃
    assert len(diff["divergences"]) == 1
    assert diff["divergences"][0]["impact"] == "high"
    assert diff["divergences"][0]["round"] == 1
    # causal_chain：confidence 钳制 [0,1]；缺 cause 的条目被丢弃
    assert len(diff["causal_chain"]) == 1
    assert diff["causal_chain"][0]["confidence"] == 1.0
    # canon_events_affected：合法枚举保留，枚举外归为 different
    aff = diff["canon_events_affected"]
    assert len(aff) == 2
    assert aff[0]["outcome"] == "unlikely_to_happen" and aff[0]["confidence"] == 0.9
    assert aff[1]["outcome"] == "different" and aff[1]["confidence"] == 0.5
    assert diff["outcome_summary"].startswith("反事实世界")
    # prompt 携带正典材料（分析师视角）与分支点信息
    prompt = client.calls[0][0][0]["content"]
    assert "宋江不接受招安" in prompt
    assert "第八十三回" in prompt          # T0 后回目（正典骨架）
    assert "梁山泊四征方腊" in prompt      # 正典片段
    assert "第八十一回" not in prompt.split("【分支点之后的原史回目】")[1]


def test_analyst_degrades_on_llm_failure():
    from strategy_forge.engine.causal_analyst import analyze_counterfactual_diff

    client = _FakeClient(exc=RuntimeError("connection refused"))
    diff = asyncio.run(analyze_counterfactual_diff(
        hypothesis="x", branch_title="第八十二回", branch_chapter_index=1,
        client=client))
    assert diff["degraded"] is True
    assert "connection refused" in diff["reason"]
    assert diff["causal_chain"] == []


def test_analyst_degrades_on_unparseable():
    from strategy_forge.engine.causal_analyst import analyze_counterfactual_diff

    client = _FakeClient(content="抱歉，我无法完成这个任务。")
    diff = asyncio.run(analyze_counterfactual_diff(
        hypothesis="x", branch_title="第八十二回", branch_chapter_index=1,
        client=client))
    assert diff["degraded"] is True
    assert "解析" in diff["reason"]


def test_analyst_short_circuits_without_config():
    """无假设且无分支点：不发 LLM 调用，直接降级。"""
    from strategy_forge.engine.causal_analyst import analyze_counterfactual_diff

    client = _FakeClient(content="{}")
    diff = asyncio.run(analyze_counterfactual_diff(
        hypothesis="", branch_title="", client=client))
    assert diff["degraded"] is True
    assert "无反事实假设" in diff["reason"]
    assert client.calls == []


# ── C. 故事因果 sidecar ─────────────────────────────────────────────────────

def test_save_story_causality_atomic(tmp_path):
    from strategy_forge.engine.causal_analyst import save_story_causality

    graph = SimpleNamespace(db_dir=tmp_path)
    diff = {"branch_title": "第八十二回", "hypothesis": "宋江不接受招安",
            "causal_chain": [{"cause": "拒绝招安", "effect": "独立武装",
                              "confidence": 0.8, "note": ""}]}
    p = save_story_causality(graph, diff)
    assert p == tmp_path / "story_causality.json"
    data = json.loads(p.read_text(encoding="utf-8"))
    assert data["causal_chain"][0]["cause"] == "拒绝招安"
    assert data["hypothesis"] == "宋江不接受招安"
    # 原子写：无 .tmp 残留
    assert not (tmp_path / "story_causality.json.tmp").exists()
    # 空因果链 → 不写文件；无 db_dir 的图 → None
    assert save_story_causality(graph, {"causal_chain": []}) is None
    assert save_story_causality(SimpleNamespace(), diff) is None


# ── D. phase5 接线 ──────────────────────────────────────────────────────────

def _mk_phase5_orch(tmp_path, monkeypatch, captured):
    """最小 orchestrator（__new__ 构造，test_accuracy_fixes 同款风格）。"""
    from strategy_forge.engine import causal_analyst as ca_mod
    from strategy_forge.engine import reporter as rep_mod
    from strategy_forge.engine.models import DeductionReport, DeductionSession
    from strategy_forge.engine.orchestrator import DeductionOrchestrator

    async def _fake_generate_report(**kw):
        return DeductionReport(session_id="s1", summary="s", conclusion="c")

    async def _fake_analyze(**kw):
        captured.update(kw)
        return {"degraded": False, "hypothesis": kw.get("hypothesis", ""),
                "branch_title": kw.get("branch_title", ""),
                "causal_chain": [{"cause": "拒绝招安", "effect": "独立武装",
                                  "confidence": 0.8, "note": ""}]}

    monkeypatch.setattr(rep_mod, "generate_report", _fake_generate_report)
    monkeypatch.setattr(ca_mod, "analyze_counterfactual_diff", _fake_analyze)
    # save_story_causality 用真实实现（写假图 db_dir）

    updates: list[dict] = []

    class _FakeStore:
        def update(self, sid, **kw):
            updates.append(kw)
            return kw

        def get(self, sid):
            return {}

        def prune_logs(self, sid):
            pass

    orch = object.__new__(DeductionOrchestrator)
    orch.session = DeductionSession(id="s1", source_material="mat",
                                    total_rounds=1)
    orch.store = _FakeStore()
    orch.graph = SimpleNamespace(db_dir=tmp_path)
    orch._rule_engine = None
    orch._states = {}
    orch._simulation_rounds = []
    orch._agents = []
    orch._preprocessor = None
    orch._pre_goals = []
    orch._goal_resolution = ""
    orch._personality_log = []
    orch._entity_registry = None
    orch._cancel = None
    orch._log = lambda p, m: None
    return orch, updates


def test_phase5_wires_counterfactual_diff(tmp_path, monkeypatch):
    captured: dict = {}
    orch, updates = _mk_phase5_orch(tmp_path, monkeypatch, captured)
    orch._branch_chapter_obj = SimpleNamespace(title="第八十二回", index=1)
    orch._counterfactual = "宋江不接受招安"
    orch._boundary_pos = 50

    asyncio.run(orch._phase5_report())

    # 分析器收到分支点 + 假设 + 行动序列
    assert captured["hypothesis"] == "宋江不接受招安"
    assert captured["branch_chapter_index"] == 1
    assert captured["branch_title"] == "第八十二回"
    payload = json.loads(updates[-1]["report_json"])
    assert payload["counterfactual"]["branch_title"] == "第八十二回"
    assert (payload["counterfactual_diff"]["causal_chain"][0]["cause"]
            == "拒绝招安")
    # 故事因果 sidecar 落盘（真实 save_story_causality）
    assert (tmp_path / "story_causality.json").exists()


def test_phase5_without_counterfactual_skips_analyst(tmp_path, monkeypatch):
    captured: dict = {}
    orch, updates = _mk_phase5_orch(tmp_path, monkeypatch, captured)
    orch._branch_chapter_obj = None
    orch._counterfactual = ""

    asyncio.run(orch._phase5_report())

    assert captured == {}  # 分析器未被调用
    payload = json.loads(updates[-1]["report_json"])
    assert "counterfactual" not in payload
    assert "counterfactual_diff" not in payload
    assert not (tmp_path / "story_causality.json").exists()
