"""第二轮审计修复回归测试（optimizer / strategic_reasoner / engine 入口钳制）。

覆盖：
1. _analyze max_win_rate 目标以 success_rate 为主键（旧版按 win_mean，名不符实）
2. _analyze 胜率的 tie-break（success_rate 相同时 win_mean 区分）
3. _analyze 用样本标准差 stdev（旧版 pstdev 低估方差 → CI95 过窄）
4. StrategicReasoner._tail_str 截断保尾 + 行对齐
5. _cached_intervention 瞬态失败不毒化（旧版拉取前置轮次标记，失败缓存 ""
   整轮，用户干预被静默丢失）
6. engine.create_session total_rounds 钳制 [1,100]（API/ensemble 直传无校验）
7. engine.set_fsm_override intensity/rounds 引擎层二次钳制
8. FsmOverrideRequest pydantic 入口约束（intensity 0-1、rounds ≥1）

全离线可跑（-m "not llm" 基线内）。
"""
import os
import statistics
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from strategy_forge.engine.optimizer import (
    RunResult,
    SimulationOutcome,
    StrategyOptimizer,
)


def _mk_runs(name: str, idx: int, wins: list[float], succ: list[bool],
             cost: float = 0.5) -> list[RunResult]:
    return [
        RunResult(scenario=name, iteration=i, seed=i, temperature=0.5,
                  outcome=SimulationOutcome(success=s, win_score=w, cost=cost,
                                            rationale="r"),
                  action_count=1, scenario_index=idx)
        for i, (w, s) in enumerate(zip(wins, succ, strict=True))
    ]


# ── 1/2. max_win_rate 目标语义 ──

def test_analyze_max_win_rate_uses_success_rate():
    """P3-5：目标"最高胜率"应以达成率（success_rate）为主键。

    方案A 平均达成度高但从未"达成"（success=False），方案B 达成度低但
    全部达成——按名称语义应推荐 B；旧版按 win_mean 推荐 A。
    """
    opt = StrategyOptimizer(engine=None)
    results = (
        _mk_runs("强攻", 0, [0.9, 0.9], [False, False])
        + _mk_runs("稳扎", 1, [0.1, 0.2], [True, True])
    )
    scenarios = [{"name": "强攻", "directive": "a"}, {"name": "稳扎", "directive": "b"}]
    report = opt._analyze(results, scenarios, "max_win_rate", "目标X")
    assert report["recommended"]["name"] == "稳扎", (
        f"max_win_rate 应推荐达成率高的方案: {report['recommended']}")


def test_analyze_max_win_rate_tiebreak_win_mean():
    """达成率相同时以 win_mean tie-break（不退化为首选项选择）。"""
    opt = StrategyOptimizer(engine=None)
    results = (
        _mk_runs("高达成", 0, [0.8, 0.8], [True, True])
        + _mk_runs("低达成", 1, [0.3, 0.3], [True, True])
    )
    scenarios = [{"name": "高达成"}, {"name": "低达成"}]
    report = opt._analyze(results, scenarios, "max_win_rate", "目标X")
    assert report["recommended"]["name"] == "高达成"


# ── 3. 样本标准差 ──

def test_analyze_uses_sample_stdev():
    """P3-5：win_stdev 应为样本标准差（n-1），旧版 pstdev 系统性低估。"""
    opt = StrategyOptimizer(engine=None)
    wins = [0.2, 0.4, 0.6]
    results = _mk_runs("S", 0, wins, [True] * 3)
    report = opt._analyze(results, [{"name": "S"}], "balanced", "目标X")
    stat = report["scenarios"][0]
    assert stat["win_stdev"] == round(statistics.stdev(wins), 4), (
        f"应为样本标准差: {stat['win_stdev']}")
    assert stat["win_stdev"] != round(statistics.pstdev(wins), 4), "仍是总体标准差"


# ── 4. _tail_str ──

def test_tail_str_keeps_tail_and_aligns_line():
    """P3-1：截断保尾（丢旧事件）并对齐到首个完整行（不留半行）。"""
    from strategy_forge.engine.strategic_reasoner import StrategicReasoner

    s = "l1\nl2\nl3\nl4"
    assert StrategicReasoner._tail_str(s, 5) == "l4"      # 尾部对齐行首
    assert StrategicReasoner._tail_str("abc", 10) == "abc"  # 短于限制原样
    assert StrategicReasoner._tail_str("aaaa\nbbbbbb", 4) == "bbbb"  # 尾部无换行
    assert StrategicReasoner._tail_str(None, 10) == ""


# ── 5. 干预缓存不毒化 ──

class _FlakyPreprocessor:
    """第一次拉取抛异常（模拟嵌入服务抖动），第二次成功。"""

    def __init__(self):
        self.calls = 0

    def retrieve_latest_intervention(self):
        self.calls += 1
        if self.calls == 1:
            raise RuntimeError("embedding service blip")
        return {"content": "优先保障粮食安全"}


def test_cached_intervention_no_poison_on_transient_failure():
    """P3-6：瞬态失败不得置轮次标记——同轮后续调用应重试成功。"""
    from strategy_forge.engine.strategic_reasoner import StrategicReasoner

    pre = _FlakyPreprocessor()
    r = StrategicReasoner(preprocessor=pre)
    assert r._cached_intervention(1) == ""          # 首次失败 → 空
    assert pre.calls == 1
    out = r._cached_intervention(1)                 # 同轮重试 → 成功
    assert "粮食" in out, f"瞬态失败后未重试成功: {out!r}"
    assert r._cached_intervention(1) == out         # 成功后命中缓存（不再拉取）
    assert pre.calls == 2


def test_cached_intervention_empty_success_marks_round():
    """拉取成功但无内容：置标记缓存空串（避免整轮重复空拉取）。"""
    from strategy_forge.engine.strategic_reasoner import StrategicReasoner

    class EmptyPre:
        def __init__(self):
            self.calls = 0

        def retrieve_latest_intervention(self):
            self.calls += 1
            return None

    pre = EmptyPre()
    r = StrategicReasoner(preprocessor=pre)
    assert r._cached_intervention(2) == ""
    assert r._cached_intervention(2) == ""
    assert pre.calls == 1, "成功空结果应缓存，不得重复拉取"


# ── 6/7/8. 入口钳制 ──

@pytest.fixture
def engine(env_tmp):
    from strategy_forge.engine.engine import DeductionEngine
    e = DeductionEngine(env_tmp)
    yield e
    e.close()


@pytest.fixture
def env_tmp(monkeypatch, tmp_path):
    from strategy_forge.core.config import config
    monkeypatch.setattr(config, "deduction_data_dir", tmp_path / "data")
    return tmp_path


@pytest.mark.parametrize("raw,expected", [(0, 1), (-5, 1), (500, 100), (7, 7)])
def test_create_session_clamps_total_rounds(engine, raw, expected):
    """P3-5：total_rounds 钳制 [1,100]（API/ensemble 直传 config 无校验）。"""
    s = engine.create_session("t", "种子材料", {"total_rounds": raw})
    cfg = engine.session_store.get(s.id)["config_json"]
    assert cfg["total_rounds"] == expected


def test_create_session_drops_invalid_total_rounds(engine):
    """非整数 total_rounds 移除走默认（编排器 config.get 默认 10）。"""
    s = engine.create_session("t", "种子材料", {"total_rounds": "abc"})
    cfg = engine.session_store.get(s.id)["config_json"]
    assert "total_rounds" not in cfg


def test_set_fsm_override_clamps(engine):
    """P3-5：引擎层二次钳制——intensity [0,1]、rounds [1,100]。"""
    s = engine.create_session("t", "种子材料", {})
    engine.set_fsm_override(s.id, "agent1", "attack", intensity=5.0, rounds=10**9)
    ov = engine._fsm_overrides[s.id]["agent1"]
    assert ov["intensity"] == 1.0
    assert ov["remaining"] == 100
    engine.set_fsm_override(s.id, "agent2", "attack", intensity=-1.0, rounds=0)
    ov2 = engine._fsm_overrides[s.id]["agent2"]
    assert ov2["intensity"] == 0.0
    assert ov2["remaining"] == 1


def test_fsm_override_request_pydantic_constraints():
    """P3-5：FsmOverrideRequest 入口约束（ge/le），越界在 pydantic 层拒绝。"""
    from pydantic import ValidationError

    from strategy_forge.api.routes import FsmOverrideRequest

    with pytest.raises(ValidationError):
        FsmOverrideRequest(agent="a", action_type="x", intensity=2.0)
    with pytest.raises(ValidationError):
        FsmOverrideRequest(agent="a", action_type="x", intensity=-0.1)
    with pytest.raises(ValidationError):
        FsmOverrideRequest(agent="a", action_type="x", rounds=0)
    with pytest.raises(ValidationError):
        FsmOverrideRequest(agent="a", action_type="x", rounds=10**9)
    ok = FsmOverrideRequest(agent="a", action_type="x", intensity=0.5, rounds=3)
    assert ok.intensity == 0.5 and ok.rounds == 3
