"""锚点链路三缺口修复的回归测试（全部离线可跑，-m "not llm" 基线内）。

缺口 1：集成推演继承推演前目标（config 透传保证）。
缺口 2：锚点收敛情况随报告落盘（goal_resolution payload + 前端可消费）。
缺口 3：锚点对齐打分走分词（jieba）而非贪婪定长切块；
        「外部指令」槽位取多条高优先级指令（反事实假设不再遮蔽推演前目标）。
"""
from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import pytest

# ══════════════════════════════════════════════════════════════════════════
# 1. preprocessor：retrieve_directives 多条检索（缺口 3b）
# ══════════════════════════════════════════════════════════════════════════

class _FakeEventTable:
    """LanceDB 事件表桩：rows 为 to_list() 形态；where 可模拟不支持。"""

    def __init__(self, rows, where_supported: bool = True):
        self._rows = rows
        self._where_supported = where_supported

    def search(self):
        outer = self

        class _Search:
            def where(self, _clause):
                if not outer._where_supported:
                    raise RuntimeError("where pushdown unsupported")
                return self

            def limit(self, _n):
                return self

            def to_list(self):
                return outer._rows
        return _Search()

    def to_arrow(self):
        outer = self

        class _Arrow:
            def to_pydict(self):
                return {
                    "event_id": [str(i) for i in range(len(outer._rows))],
                    "content": [r.get("content", "") for r in outer._rows],
                    "round_number": [r.get("round_number", 0) for r in outer._rows],
                    "priority": [r.get("priority", 0.0) for r in outer._rows],
                    "event_type": [r.get("event_type", "") for r in outer._rows],
                }
        return _Arrow()


def _mk_preprocessor(table):
    from strategy_forge.engine.preprocessor import DeductionPreprocessor
    pp = object.__new__(DeductionPreprocessor)
    pp._event_table = table
    return pp


def test_retrieve_directives_multi_dedup_and_sort():
    """多条高优先级指令按 (-priority, -round) 排序、内容去重、截断到 limit。"""
    rows = [
        {"content": "【导演提示·第3轮】尚无法判定", "priority": 0.95,
         "round_number": 3, "event_type": "user_intervention"},
        {"content": "反事实假设：宋江不接受招安", "priority": 0.95,
         "round_number": 0, "event_type": "immutable_goal"},
        {"content": "推演前目标：建立稳定贸易网络", "priority": 0.9,
         "round_number": 0, "event_type": "immutable_goal"},
        {"content": "【导演提示·第3轮】尚无法判定", "priority": 0.95,
         "round_number": 3, "event_type": "user_intervention"},  # 重复内容
    ]
    pp = _mk_preprocessor(_FakeEventTable(rows))
    ds = pp.retrieve_directives(limit=3)
    assert len(ds) == 3, f"重复内容应被去重: {ds}"
    # 同优先级按轮次倒序（导演提示 round=3 在假设 round=0 之前）
    assert ds[0]["content"].startswith("【导演提示")
    assert ds[1]["content"] == "反事实假设：宋江不接受招安"
    assert ds[2]["content"] == "推演前目标：建立稳定贸易网络"
    # limit 截断
    assert len(pp.retrieve_directives(limit=2)) == 2


def test_retrieve_directives_scan_fallback_filters_low_priority():
    """where 不可用时回退全表扫描：低优先级普通事件被过滤，指令保留。"""
    rows = [
        {"content": "推演前目标：稳定粮价", "priority": 0.9,
         "round_number": 0, "event_type": "immutable_goal"},
        {"content": "普通推演事件", "priority": 0.3,
         "round_number": 1, "event_type": "simulation"},
        {"content": "用户干预：注意侧翼", "priority": 0.0,
         "round_number": 2, "event_type": "user_intervention"},
    ]
    pp = _mk_preprocessor(_FakeEventTable(rows, where_supported=False))
    ds = pp.retrieve_directives(limit=3)
    contents = [d["content"] for d in ds]
    assert "普通推演事件" not in contents, "低优先级普通事件不得进入指令槽"
    assert "推演前目标：稳定粮价" in contents
    assert "用户干预：注意侧翼" in contents, "event_type 命中即保留（即使 priority=0）"


def test_retrieve_latest_intervention_compat_and_empty():
    """兼容接口：单条检索返回优先级最高者；空表/无表返回 None/[]。"""
    rows = [
        {"content": "目标A", "priority": 0.9, "round_number": 0,
         "event_type": "immutable_goal"},
        {"content": "假设B", "priority": 0.95, "round_number": 0,
         "event_type": "immutable_goal"},
    ]
    pp = _mk_preprocessor(_FakeEventTable(rows))
    top = pp.retrieve_latest_intervention()
    assert top is not None and top["content"] == "假设B"

    empty = _mk_preprocessor(_FakeEventTable([]))
    assert empty.retrieve_latest_intervention() is None
    assert empty.retrieve_directives() == []

    no_table = _mk_preprocessor(None)
    assert no_table.retrieve_latest_intervention() is None
    assert no_table.retrieve_directives() == []


# ══════════════════════════════════════════════════════════════════════════
# 2. reasoner：指令槽多条拼接 + 旧接口回退（缺口 3b）
# ══════════════════════════════════════════════════════════════════════════

def test_cached_intervention_multi_directive():
    """retrieve_directives 在场时，指令槽拼接多条（假设+目标都在）。"""
    from strategy_forge.engine.strategic_reasoner import StrategicReasoner

    class _MultiPP:
        def retrieve_directives(self, limit=3):
            return [
                {"content": "反事实假设：宋江不接受招安", "priority": 0.95},
                {"content": "推演前目标：建立稳定贸易网络", "priority": 0.9},
            ]

    r = StrategicReasoner(preprocessor=_MultiPP())
    text = r._cached_intervention(1)
    assert "宋江不接受招安" in text and "稳定贸易网络" in text, \
        f"两条指令都应进入指令槽: {text!r}"
    # 第二轮命中缓存（不重复检索）
    assert r._cached_intervention(1) == text


def test_cached_intervention_legacy_single_fallback():
    """预处理器只有旧单条接口时行为不变（无 '- ' 前缀、单条原样）。"""
    from strategy_forge.engine.strategic_reasoner import StrategicReasoner

    class _LegacyPP:
        def retrieve_latest_intervention(self):
            return {"content": "优先保障粮食安全"}

    r = StrategicReasoner(preprocessor=_LegacyPP())
    assert r._cached_intervention(1) == "优先保障粮食安全"


def test_cached_intervention_no_preprocessor():
    from strategy_forge.engine.strategic_reasoner import StrategicReasoner
    r = StrategicReasoner()
    assert r._cached_intervention(1) == ""


# ══════════════════════════════════════════════════════════════════════════
# 3. reasoner：锚点对齐打分走 jieba 分词（缺口 3a）
# ══════════════════════════════════════════════════════════════════════════

def test_immutable_goal_alignment_uses_tokenizer():
    """旧版贪婪定长切块（"保障粮食"/"安全和能"/"源供应"）对锚点句几乎零命中；
    jieba 分词后"粮食/安全"应让命中锚点的候选胜出。

    候选顺序刻意把命中项放第二：旧版两者同分 0 → 稳定排序保持第一项在前，
    本测试在旧实现下必失败（ discriminating ）。
    """
    from strategy_forge.engine.models import DeductionAgentProfile
    from strategy_forge.engine.strategic_reasoner import StrategicReasoner

    cands = [
        {"action": "compete", "target": "", "content": "维持现状，按兵不动观察各方动向",
         "rationale": "稳妥起见", "risk_level": "medium"},
        {"action": "compete", "target": "", "content": "立即收储粮食，优先保障区域粮食安全",
         "rationale": "围绕核心目标行动", "risk_level": "medium"},
    ]
    payload = json.dumps(cands, ensure_ascii=False)
    r = StrategicReasoner(candidate_count=2,
                          immutable_goals=["保障粮食安全和能源供应"],
                          chat_fn=lambda m, s, t: payload)
    agent = DeductionAgentProfile(entity_id="e1", name="测试体", persona="稳健")
    result = asyncio.run(r.reason(agent, {"recent_events": "无"}, 1))
    selected = result["selected"]
    assert "粮食" in selected.get("content", "") or "安全" in selected.get("content", ""), \
        f"锚点对齐候选应被选中（jieba 分词命中），实际: {selected}"


def test_immutable_goal_observe_penalty_still_applies():
    """有锚点时 observe 候选仍受 -0.2 惩罚（回归保护：重构未破坏既有项）。"""
    from strategy_forge.engine.models import DeductionAgentProfile
    from strategy_forge.engine.strategic_reasoner import StrategicReasoner

    cands = [
        {"action": "observe", "target": "", "content": "观察各方动向",
         "rationale": "情报优先", "risk_level": "low"},
        {"action": "compete", "target": "", "content": "与盟友商讨防务协作",
         "rationale": "巩固关系", "risk_level": "medium"},
    ]
    payload = json.dumps(cands, ensure_ascii=False)
    r = StrategicReasoner(candidate_count=2,
                          immutable_goals=["巩固北方防线"],
                          chat_fn=lambda m, s, t: payload)
    agent = DeductionAgentProfile(entity_id="e1", name="测试体", persona="稳健")
    result = asyncio.run(r.reason(agent, {"recent_events": "无"}, 1))
    # observe: low risk +0.1 - 0.2(observe罚) = -0.1；compete: medium 0 - 0.2? 不，
    # compete 无 observe 罚 → 0。compete 应胜出（锚点在场惩罚观望）。
    assert result["selected"].get("action") == "compete", \
        f"有锚点时不应选 observe: {result['selected']}"


# ══════════════════════════════════════════════════════════════════════════
# 4. orchestrator：锚点收敛情况落盘（缺口 2）
# ══════════════════════════════════════════════════════════════════════════

def _mk_min_orch():
    from strategy_forge.engine.orchestrator import DeductionOrchestrator
    orch = object.__new__(DeductionOrchestrator)
    orch._pre_goals = []
    orch._goal_resolution = ""
    orch._goal_converged = False
    orch._goal_converged_round = 0
    orch._goal_check_count = 0
    orch._goal_last_gap = ""
    return orch


def test_goal_resolution_payload_none_without_goals():
    """未设置推演前目标 → payload 为 None（普通推演报告零变化）。"""
    orch = _mk_min_orch()
    assert orch._goal_resolution_payload() is None
    # 空串目标同样视为未设置
    orch._pre_goals = ["  ", ""]
    assert orch._goal_resolution_payload() is None


def test_goal_resolution_payload_converged_and_unconverged():
    orch = _mk_min_orch()
    orch._pre_goals = ["宋江能否取代晁盖成为泊主"]
    # 未收敛形态
    p = orch._goal_resolution_payload()
    assert p == {"goals": ["宋江能否取代晁盖成为泊主"], "converged": False,
                 "resolution": "", "converged_round": 0, "checks": 0, "last_gap": ""}
    # 收敛形态
    orch._goal_converged = True
    orch._goal_resolution = "宋江经晁盖遗言确立继位合法性"
    orch._goal_converged_round = 6
    orch._goal_check_count = 2
    p = orch._goal_resolution_payload()
    assert p["converged"] is True and p["converged_round"] == 6
    assert p["resolution"] == "宋江经晁盖遗言确立继位合法性"
    # 属性缺失（__new__ 构造的更老快照）也不崩
    bare = object.__new__(type(orch))
    bare._pre_goals = ["x"]
    assert bare._goal_resolution_payload()["converged"] is False


def test_phase5_persists_goal_resolution(tmp_path, monkeypatch):
    """_phase5_report 把 goal_resolution 写进 report_json（前端可消费）。"""
    from strategy_forge.engine import reporter as rep_mod
    from strategy_forge.engine.models import DeductionReport, DeductionSession
    from strategy_forge.engine.orchestrator import DeductionOrchestrator

    async def _fake_generate_report(**kw):
        return DeductionReport(session_id="s1", summary="s", conclusion="c")

    monkeypatch.setattr(rep_mod, "generate_report", _fake_generate_report)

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
    orch.session = DeductionSession(id="s1", source_material="mat", total_rounds=3)
    orch.store = _FakeStore()
    orch.graph = SimpleNamespace(db_dir=tmp_path)
    orch._rule_engine = None
    orch._states = {}
    orch._simulation_rounds = []
    orch._agents = []
    orch._preprocessor = None
    orch._pre_goals = ["梁山泊主之争的结局"]
    orch._goal_resolution = "宋江继位"
    orch._goal_converged = True
    orch._goal_converged_round = 3
    orch._goal_check_count = 1
    orch._goal_last_gap = ""
    orch._personality_log = []
    orch._entity_registry = None
    orch._cancel = None
    orch._branch_chapter_obj = None
    orch._counterfactual = ""
    orch._log = lambda p, m: None

    asyncio.run(orch._phase5_report())

    saved = next(u for u in updates if "report_json" in u)["report_json"]
    payload = json.loads(saved) if isinstance(saved, str) else saved
    gr = payload.get("goal_resolution")
    assert gr is not None, f"report_json 缺 goal_resolution: {list(payload)}"
    assert gr["goals"] == ["梁山泊主之争的结局"]
    assert gr["converged"] is True
    assert gr["resolution"] == "宋江继位"
    assert gr["converged_round"] == 3


def test_phase5_without_goals_omits_key(tmp_path, monkeypatch):
    """无推演前目标 → payload 不携带 goal_resolution 键（零变化保证）。"""
    from strategy_forge.engine import reporter as rep_mod
    from strategy_forge.engine.models import DeductionReport, DeductionSession
    from strategy_forge.engine.orchestrator import DeductionOrchestrator

    async def _fake_generate_report(**kw):
        return DeductionReport(session_id="s1", summary="s", conclusion="c")

    monkeypatch.setattr(rep_mod, "generate_report", _fake_generate_report)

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
    orch.session = DeductionSession(id="s1", source_material="mat", total_rounds=3)
    orch.store = _FakeStore()
    orch.graph = SimpleNamespace(db_dir=tmp_path)
    orch._rule_engine = None
    orch._states = {}
    orch._simulation_rounds = []
    orch._agents = []
    orch._preprocessor = None
    orch._pre_goals = []
    orch._personality_log = []
    orch._entity_registry = None
    orch._cancel = None
    orch._branch_chapter_obj = None
    orch._counterfactual = ""
    orch._log = lambda p, m: None

    asyncio.run(orch._phase5_report())

    saved = next(u for u in updates if "report_json" in u)["report_json"]
    payload = json.loads(saved) if isinstance(saved, str) else saved
    assert "goal_resolution" not in payload


# ══════════════════════════════════════════════════════════════════════════
# 5. ensemble：config（含 pre_goals 锚点）透传给每次运行（缺口 1 后端保证）
# ══════════════════════════════════════════════════════════════════════════

def test_ensemble_passes_pre_goals_to_every_run():
    """前端修复后锚点经 config 进入集成推演；后端必须原样透传给每个子会话。"""
    from strategy_forge.engine.ensemble import run_ensemble

    created: list[dict] = []

    class _FakeEngine:
        session_store = SimpleNamespace(
            get=lambda sid: {"status": "failed", "error": "stub"})

        def create_session(self, title, source_material, cfg):
            created.append(cfg)
            return SimpleNamespace(id=f"s-{len(created)}")

        async def start(self, sid):
            pass

    # 两次运行都"失败" → run_ensemble 聚合前抛 RuntimeError；
    # 但 create_session 已捕获，可断言锚点透传。
    with pytest.raises(RuntimeError):
        asyncio.run(run_ensemble(
            _FakeEngine(), "材料",
            config={"domain": "narrative", "total_rounds": 3,
                    "pre_goals": ["建立稳定贸易网络"]},
            n_runs=2))
    assert len(created) == 2
    assert all(c.get("pre_goals") == ["建立稳定贸易网络"] for c in created), \
        f"锚点未透传到每次运行: {created}"
