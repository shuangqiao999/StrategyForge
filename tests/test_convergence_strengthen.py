"""收敛机制强化（L1 判据阶梯 / L2 终局倒计时 / L3 上限兜底裁决）回归测试。

背景：轮数设定移除后改为自适应上限（有目标 100 轮），需避免"烧满上限仍
无推演结果"——L1 按严格判据失败次数阶梯放宽收敛判据（把"永不收敛"变成
"带限定词的早期收敛"）；L2 最后 10 轮窗口起点注入期限指令（读秒效应）；
L3 跑满上限仍未收敛时追加一次最宽判据裁决（best-effort 方向性结论）。
离线可跑（不触 LLM/嵌入服务）。
"""
import asyncio
from unittest import mock

from strategy_forge.engine.models import (
    DeductionAgentProfile,
    DeductionSession,
    SimulationRound,
)
from strategy_forge.engine.orchestrator import (
    DeductionOrchestrator,
    _convergence_criteria,
)

# ── L1：收敛判据阶梯（纯函数）──

def test_criteria_strict_tier_competitive():
    """前 3 次判定维持严格判据（竞争型要求决定性力量对比变化）。"""
    for count in (1, 2, 3):
        criterion, _example, note = _convergence_criteria(["A公司最终胜出"], count)
        assert "决定性的力量对比变化" in criterion
        assert note == ""


def test_criteria_strict_tier_descriptive():
    """描述性目标严格档：不强求摊牌（原行为保留）。"""
    criterion, _example, note = _convergence_criteria(["未来半年的局势走向"], 2)
    assert "描述性/预测型推演" in criterion
    assert note == ""


def test_criteria_relaxed_tier():
    """第 4-5 次判定：放宽为方向性结论判据，tier_note 对裁判透明。"""
    for count in (4, 5):
        criterion, example, note = _convergence_criteria(["A公司最终胜出"], count)
        assert "方向性判断判据" in criterion
        assert "方向性判断：" in example
        assert "放宽判据" in note and str(count) in note


def test_criteria_widest_tier():
    """第 6 次起：最宽判据（趋势+立场即收敛），tier_note 说明放宽。"""
    for count in (6, 9):
        criterion, example, note = _convergence_criteria(["A公司最终胜出"], count)
        assert "最宽判据" in criterion
        assert "方向性判断" in example
        assert "最宽判据" in note


# ── phase4 最小 harness（同 test_accuracy_fixes 模式，扩展收敛强化所需桩）──

def _run_phase4(config, pre_goals, *, total_rounds_session,
                check_result=(False, ""), best_effort=("", "")):
    """跑一次 _phase4_simulation，收敛判定/兜底裁决打桩，返回编排器实例。"""
    captured: dict = {}

    class FakeEngine:
        def __init__(self, **kwargs):
            captured.update(kwargs)
            self._personality_log = []

        async def run_round(self, rnd):
            return SimulationRound(round_number=rnd, actions=[])

        def flush_pending_delays_final(self, rnd):
            return []

    class FakeStore:
        def __init__(self, cfg):
            self._cfg = cfg
            self.updates: list[dict] = []

        def get(self, sid):
            return {"id": sid, "config_json": self._cfg}

        def update(self, sid, **kw):
            self.updates.append(kw)

    class FakePP:
        def __init__(self):
            self.calls: list[dict] = []

        def add_event_memory(self, **kw):
            self.calls.append(kw)

    orch = object.__new__(DeductionOrchestrator)
    orch.session = DeductionSession(id="s-conv", title="t", source_material="mat",
                                    total_rounds=total_rounds_session)
    orch.store = FakeStore(config)
    orch.graph = None
    orch._rule_engine = None
    orch._states = {}
    orch._agents = [DeductionAgentProfile(entity_id="e0", name="unit0", persona="p")]
    orch._log = lambda p, m: None
    orch._cancel = None
    orch._preprocessor = FakePP()
    orch._pre_goals = pre_goals
    orch._quick_mode = False
    orch._enable_narrate = False
    orch._enable_multi_action = False
    orch._max_actions = 3
    orch._weather = ""
    orch._terrain = ""
    orch._max_concurrent = None
    orch._resume_start_round = 0
    orch._fsm_override_store = None
    orch._round_callback = None
    orch._resume_snapshot = None
    orch._simulation_rounds = []
    orch._goal_converged = False
    orch._goal_converged_round = 0
    orch._goal_check_count = 0
    orch._goal_last_gap = ""
    orch._goal_resolution = ""
    orch._best_effort = False
    orch._best_effort_confidence = ""

    async def _fake_check(rounds):
        return check_result

    async def _fake_best(rounds):
        return best_effort

    orch._check_goal_convergence = _fake_check
    orch._final_best_effort_verdict = _fake_best

    import strategy_forge.algorithms.module_utils as mu_mod
    import strategy_forge.engine.simulator as sim_mod
    with mock.patch.object(sim_mod, "SimulationEngine", FakeEngine), \
         mock.patch.object(mu_mod, "build_module_chain", return_value=[]):
        asyncio.run(orch._phase4_simulation())
    return orch


def _countdown_calls(orch):
    return [c for c in orch._preprocessor.calls if "终局倒计时" in c.get("content", "")]


# ── L2：终局倒计时压力 ──

def test_countdown_injected_once_at_window_start():
    """12 轮会话：倒计时仅在第 2 轮（窗口起点，剩余 10 轮）注入一次。"""
    orch = _run_phase4({"total_rounds": 12}, ["核心问题"], total_rounds_session=12)
    cd = _countdown_calls(orch)
    assert len(cd) == 1
    assert cd[0]["round_number"] == 2
    assert "10 轮后到达" in cd[0]["content"]
    assert cd[0]["agent_id"] == "director"
    assert cd[0]["priority"] == 0.97
    assert cd[0]["event_type"] == "user_intervention"


def test_countdown_skipped_for_short_sessions():
    """短会话（≤10 轮，如快速模式）无倒计时窗口——不注入。"""
    orch = _run_phase4({"total_rounds": 5}, ["核心问题"], total_rounds_session=5)
    assert not _countdown_calls(orch)


def test_countdown_skipped_without_goals():
    """无目标会话没有核心问题可裁决——不注入倒计时。"""
    orch = _run_phase4({"total_rounds": 12}, [], total_rounds_session=12)
    assert not _countdown_calls(orch)


# ── L3：上限兜底方向性裁决 ──

def test_best_effort_verdict_applied_at_cap():
    """跑满上限未收敛 → 兜底方向性裁决写入 resolution，payload 携带标记。"""
    orch = _run_phase4({"total_rounds": 2}, ["核心问题"], total_rounds_session=2,
                       check_result=(False, ""),
                       best_effort=("方向性判断：A已占优", "高"))
    assert orch._goal_resolution == "方向性判断：A已占优"
    assert orch._best_effort is True
    assert orch._best_effort_confidence == "高"
    payload = orch._goal_resolution_payload()
    assert payload["best_effort"] is True
    assert payload["confidence"] == "高"
    assert payload["converged"] is False
    assert payload["resolution"] == "方向性判断：A已占优"


def test_best_effort_skipped_when_converged():
    """已收敛会话（第 3 轮判定通过提前收束）不触发兜底裁决。"""
    orch = _run_phase4({"total_rounds": 6}, ["核心问题"], total_rounds_session=6,
                       check_result=(True, "明确答案"),
                       best_effort=("兜底不该触发", "低"))
    assert orch._goal_converged is True
    assert orch._goal_converged_round == 3
    assert orch._goal_resolution == "明确答案"
    assert orch._best_effort is False


def test_best_effort_failure_falls_back():
    """兜底裁决 LLM 失败（空 verdict）→ 保持未收敛呈现，不阻塞报告。"""
    orch = _run_phase4({"total_rounds": 2}, ["核心问题"], total_rounds_session=2,
                       check_result=(False, ""), best_effort=("", ""))
    assert orch._best_effort is False
    payload = orch._goal_resolution_payload()
    assert payload["best_effort"] is False
    assert payload["resolution"] == ""


def test_best_effort_skipped_without_goals():
    """无目标会话无核心问题——不触发兜底裁决，payload 为 None。"""
    orch = _run_phase4({"total_rounds": 2}, [], total_rounds_session=2,
                       best_effort=("兜底不该触发", "低"))
    assert orch._best_effort is False
    assert orch._goal_resolution == ""
    assert orch._goal_resolution_payload() is None
