"""架构改造·阶段 1 回归测试：推演质量评估层（deduction_eval）。

背景：StrategyForge 此前无法回答"什么是好的推演"——一次推演跑完没有
手段判断好坏。评估层给出确定性五维评分卡，本测试固化各维度行为。

覆盖：
1. 叙事-裁决一致性：矛盾检测（叙事称胜出、裁决无达标方）与一致
2. 行动-指标耦合：叙事跑在机制前（强断言零变化）vs 有变化背书
3. 结果合理性：阈值偏苛（接近达标却无一达标）+ 淘汰率过高
4. 目标-模式匹配：描述性问题套胜负框架 + 收敛未达成
5. 机制效率：行动空转
6. 维度缺失重归一（叙事模式无 verdict、旧 payload 缺 action_stats）
7. score_from_payload 历史回测路径 + 等级分档
8. 阶段 2 过程耦合：mark_action_outcome 逐行动一致性标记 + D2 优先
   口径/聚合回退 + reporter 事件标注 + 量化轮端到端写入验证
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

os.environ.setdefault("FORGE_PROVIDER", "lmstudio")
os.environ.setdefault("FORGE_EMBED_PROVIDER", "lmstudio")
_REPO_RULE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "rule")
os.environ["FORGE_RULE_DIR"] = os.path.abspath(_REPO_RULE_DIR)

from strategy_forge.core.deduction_eval import (
    _grade,
    compute_action_stats,
    evaluate_deduction,
    mark_action_outcome,
    score_from_payload,
)
from strategy_forge.engine.models import EntityState, SimulationAction, SimulationRound
from strategy_forge.engine.reporter import _outcome_marker


def _state(name, metrics, history=None):
    return EntityState(id=name, name=name, domain="test",
                       metrics=dict(metrics), history=history or [])


def _dim(q, name):
    return next(d for d in q["dimensions"] if d["name"] == name)


# ── 维度 1：叙事-裁决一致性 ──

def test_narrative_verdict_contradiction():
    """叙事称胜出、客观裁决无达标方 → 矛盾，低分 + 告警。"""
    verdict = {"winners": [], "eliminated": [], "entities": [], "targets": {"strength": 60}}
    q = evaluate_deduction(rounds=[], states={}, verdict=verdict,
                           report_summary="A公司最终胜出", report_conclusion="")
    assert _dim(q, "叙事-裁决一致性")["score"] <= 40
    assert any("矛盾" in f for f in q["flags"])


def test_narrative_verdict_aligned():
    """叙事称胜出且有达标方 → 一致，高分。"""
    verdict = {"winners": ["A公司"], "eliminated": [],
               "entities": [{"entity_id": "a", "name": "A公司"}], "targets": {}}
    q = evaluate_deduction(rounds=[], states={}, verdict=verdict,
                           report_summary="A公司最终胜出")
    assert _dim(q, "叙事-裁决一致性")["score"] >= 80


# ── 维度 2：行动-指标耦合 ──

def test_action_metric_fabrication():
    """强结果断言但零决定性变化 → 叙事跑在机制前，低分。"""
    actions = [SimulationAction(agent_id="a", action_type="decision",
                                content="封锁霍尔木兹海峡完成")]
    rounds = [SimulationRound(round_number=1, actions=actions)]
    states = {"a": _state("a", {"strength": 50}, history=[])}
    stats = compute_action_stats(rounds, states)
    assert stats["strong_claims"] == 1 and stats["decisive_changes"] == 0
    q = evaluate_deduction(rounds, states, verdict=None)
    assert _dim(q, "行动-指标耦合")["score"] <= 40
    assert any("跑在机制前" in f for f in q["flags"])


def test_action_metric_coupled():
    """强断言有决定性变化背书 → 高分。"""
    actions = [SimulationAction(agent_id="a", action_type="decision", content="封锁完成")]
    rounds = [SimulationRound(round_number=1, actions=actions)]
    states = {"a": _state("a", {"strength": 30},
                          history=[{"round": 1, "metric": "strength",
                                    "old": 50, "delta": -20, "new": 30}])}
    q = evaluate_deduction(rounds, states, verdict=None)
    assert _dim(q, "行动-指标耦合")["score"] >= 90


# ── 维度 3：结果合理性 ──

def test_outcome_threshold_too_strict():
    """无达标方但最接近者缺口极小 → 阈值偏苛告警。"""
    states = {"a": _state("a", {"strength": 58})}
    verdict = {"winners": [], "eliminated": [], "not_met": ["A"],
               "entities": [{"entity_id": "a", "name": "A", "success": False,
                             "win_score": 0.967, "alive": True}],
               "targets": {"strength": 60}}
    q = evaluate_deduction(rounds=[], states=states, verdict=verdict)
    assert any("偏苛" in f for f in q["flags"])
    assert _dim(q, "结果合理性")["score"] <= 60


def test_outcome_high_elimination():
    """淘汰率过高 → 告警。"""
    entities = [{"entity_id": f"e{i}", "name": f"E{i}", "success": False,
                 "win_score": 0.1, "alive": i < 2} for i in range(10)]
    eliminated = [f"E{i}" for i in range(2, 10)]
    states = {f"e{i}": _state(f"E{i}", {"strength": 10}) for i in range(10)}
    verdict = {"winners": [], "eliminated": eliminated, "entities": entities,
               "targets": {"strength": 60}}
    q = evaluate_deduction(rounds=[], states=states, verdict=verdict)
    assert any("淘汰率" in f and "过高" in f for f in q["flags"])


# ── 维度 4：目标-模式匹配 ──

def test_goal_mode_mismatch():
    """描述性问题被套入胜负框架 → 模式错配告警。"""
    states = {"a": _state("a", {"strength": 80})}
    verdict = {"winners": ["A"], "eliminated": [],
               "entities": [{"entity_id": "a", "name": "A"}], "targets": {"strength": 60}}
    q = evaluate_deduction(rounds=[], states=states, verdict=verdict,
                           pre_goals=["6个月后的世界局势"])
    assert any("模式错配" in f for f in q["flags"])
    assert _dim(q, "目标-模式匹配")["score"] <= 65


def test_goal_mode_no_convergence():
    """核心问题多次检查未收敛 → 告警。"""
    states = {"a": _state("a", {"strength": 80})}
    verdict = {"winners": ["A"], "eliminated": [],
               "entities": [{"entity_id": "a", "name": "A"}], "targets": {"strength": 60}}
    gr = {"converged": False, "checks": 5, "goals": ["谁会胜出"]}
    q = evaluate_deduction(rounds=[], states=states, verdict=verdict,
                           pre_goals=["谁会胜出"], goal_resolution=gr)
    assert any("未收敛" in f for f in q["flags"])


# ── 维度 5：机制效率 ──

def test_mechanism_spinning():
    """大量行动零决定性变化 → 空转告警。"""
    actions = [SimulationAction(agent_id="a", action_type="observe",
                                content=f"观察态势{i}") for i in range(10)]
    rounds = [SimulationRound(round_number=1, actions=actions)]
    states = {"a": _state("a", {"strength": 50}, history=[])}
    q = evaluate_deduction(rounds, states, verdict=None)
    assert _dim(q, "机制效率")["score"] <= 55
    assert any("空转" in f for f in q["flags"])


# ── 汇总：重归一 / 等级 / 空推演 ──

def test_narrative_mode_renormalization():
    """叙事模式（verdict None + 无目标）→ D1/D3/D4 缺失，仅 D2/D5 重归一。"""
    actions = [SimulationAction(agent_id="a", action_type="decision", content="推进合作")]
    rounds = [SimulationRound(round_number=1, actions=actions)]
    states = {"a": _state("a", {"strength": 50})}
    q = evaluate_deduction(rounds, states, verdict=None, pre_goals=None)
    names = {d["name"] for d in q["dimensions"]}
    assert names == {"行动-指标耦合", "机制效率"}
    assert q["overall"] > 0


def test_empty_deduction():
    """无任何可评估维度 → 无数据。"""
    q = evaluate_deduction(rounds=[], states={}, verdict=None)
    assert q["grade"] == "无数据"
    assert q["overall"] == 0.0


def test_grades():
    assert _grade(90) == "优秀"
    assert _grade(85) == "优秀"
    assert _grade(84) == "良好"
    assert _grade(70) == "良好"
    assert _grade(69) == "合格"
    assert _grade(55) == "合格"
    assert _grade(54) == "较差"


# ── 历史回测：score_from_payload ──

def test_score_from_payload_with_stats():
    """新 payload（含 action_stats）→ 全维度可评。"""
    payload = {
        "summary": "A公司最终胜出", "conclusion": "",
        "verdict": {"winners": ["A公司"], "eliminated": [],
                    "entities": [{"entity_id": "a", "name": "A公司"}],
                    "targets": {"strength": 60}},
        "final_states": {"a": {"name": "A公司", "metrics": {"strength": 80},
                                "history": [{"delta": -20}], "alive": True}},
        "goal_resolution": {"goals": ["谁会胜出"], "converged": True, "checks": 1},
        "action_stats": {"total": 10, "strong_claims": 2, "decisive_changes": 5},
    }
    q = score_from_payload(payload)
    names = {d["name"] for d in q["dimensions"]}
    assert "行动-指标耦合" in names and "机制效率" in names
    assert q["overall"] > 0


def test_score_from_payload_legacy():
    """旧 payload（无 action_stats）→ D2/D5 降级缺失，仅 D1/D3 可评。"""
    payload = {
        "summary": "无实体达标", "conclusion": "",
        "verdict": {"winners": [], "eliminated": [],
                    "entities": [{"entity_id": "a", "name": "A"}],
                    "targets": {"strength": 60}},
        "final_states": {"a": {"name": "A", "metrics": {"strength": 58},
                                "history": [], "alive": True}},
        "goal_resolution": None,
    }
    q = score_from_payload(payload)
    names = {d["name"] for d in q["dimensions"]}
    assert "行动-指标耦合" not in names and "机制效率" not in names
    assert "叙事-裁决一致性" in names and "结果合理性" in names


# ── 阶段 2：行动级叙事-结果一致性标记 ──

def test_mark_action_outcome_verdicts():
    """mark_action_outcome 三种判定 + 内部键过滤。"""
    # 强断言 + 决定性变化 → consistent
    m = mark_action_outcome("封锁行动完成，海峡已被掌控", {"strength": -12.0})
    assert m == {"strong_claim": True, "decisive": True, "verdict": "consistent"}
    # 强断言 + 无决定性变化 → overclaim
    m = mark_action_outcome("宣布重大胜利", {"strength": -2.0})
    assert m["verdict"] == "overclaim"
    # 强断言 + 空增量 → overclaim
    m = mark_action_outcome("吞并计划达成", {})
    assert m["verdict"] == "overclaim"
    # 无强断言 → neutral（即使有决定性变化）
    m = mark_action_outcome("继续观察局势", {"strength": -12.0})
    assert m == {"strong_claim": False, "decisive": True, "verdict": "neutral"}
    # 内部标记键（下划线前缀）不算决定性变化
    m = mark_action_outcome("达成封锁", {"_intel_exposed": 99.0, "strength": 1.0})
    assert m["verdict"] == "overclaim"
    # 非数值增量容错
    m = mark_action_outcome("完成部署", {"strength": "bad", "unity": 9.0})
    assert m["verdict"] == "consistent"


def test_stats_counts_marked_overclaims():
    """compute_action_stats 统计已标记行动数与过度声称数。"""
    def _act(content, outcome):
        return SimulationAction(agent_id="a", action_type="decision",
                                content=content, metadata={"outcome": outcome})
    actions = [
        _act("封锁完成", {"strong_claim": True, "decisive": False, "verdict": "overclaim"}),
        _act("继续观察", {"strong_claim": False, "decisive": False, "verdict": "neutral"}),
        SimulationAction(agent_id="a", action_type="observe", content="观察"),  # 无标记
    ]
    rounds = [SimulationRound(round_number=1, actions=actions)]
    stats = compute_action_stats(rounds, {})
    assert stats["total"] == 3
    assert stats["marked"] == 2
    assert stats["overclaims"] == 1


def test_d2_prefers_per_action_rate():
    """有逐行动标记时 D2 按过度声称率打分（90 → 35 线性）。"""
    def _act(content, verdict):
        return SimulationAction(agent_id="a", action_type="decision", content=content,
                                metadata={"outcome": {"strong_claim": verdict != "neutral",
                                                      "decisive": verdict == "consistent",
                                                      "verdict": verdict}})
    actions = [_act("封锁完成", "overclaim"), _act("掌控局势", "overclaim"),
               _act("观察", "neutral"), _act("观察2", "neutral")]
    rounds = [SimulationRound(round_number=1, actions=actions)]
    q = evaluate_deduction(rounds, {}, verdict=None)
    d2 = _dim(q, "行动-指标耦合")
    # 2/4 过度声称 → rate 0.5 → 90 - 27.5 = 62.5
    assert d2["score"] == 62.5
    assert any("过度声称" in f for f in d2["flags"])


def test_d2_legacy_aggregate_fallback():
    """无标记行动（旧路径）→ D2 退回聚合口径，行为与阶段 1 一致。"""
    actions = [SimulationAction(agent_id="a", action_type="decision",
                                content="封锁霍尔木兹海峡完成")]
    rounds = [SimulationRound(round_number=1, actions=actions)]
    states = {"a": _state("a", {"strength": 50}, history=[])}
    stats = compute_action_stats(rounds, states)
    assert stats["marked"] == 0 and stats["overclaims"] == 0
    q = evaluate_deduction(rounds, states, verdict=None)
    d2 = _dim(q, "行动-指标耦合")
    assert d2["score"] <= 40  # 聚合口径：1 断言 0 变化 → 35
    assert any("跑在机制前" in f for f in d2["flags"])


def test_outcome_marker_helper():
    """reporter._outcome_marker 仅对 overclaim 行动输出警示。"""
    oc = SimulationAction(agent_id="a", action_type="decision", content="x",
                          metadata={"outcome": {"verdict": "overclaim"}})
    ok = SimulationAction(agent_id="a", action_type="decision", content="x",
                          metadata={"outcome": {"verdict": "consistent"}})
    plain = SimulationAction(agent_id="a", action_type="decision", content="x")
    assert "过度声称" in _outcome_marker(oc)
    assert _outcome_marker(ok) == ""
    assert _outcome_marker(plain) == ""


# ── 阶段 2 集成：量化轮行动构建写入 outcome 标记 ──

def test_quantized_round_writes_outcome_marker(monkeypatch):
    """量化轮端到端冒烟（fake LLM + 真实规则引擎）：每个行动的
    metadata["outcome"] 在构建时刻即携带叙事-结果一致性判定。"""
    import asyncio

    from strategy_forge.engine.models import DeductionAgentProfile
    from strategy_forge.engine.rule_engine import RuleEngine
    from strategy_forge.engine.simulator import SimulationEngine
    from strategy_forge.engine.strategic_reasoner import StrategicReasoner

    agents = [
        DeductionAgentProfile(entity_id="a1", name="甲方", persona="p1", goals=["测试"]),
        DeductionAgentProfile(entity_id="a2", name="乙方", persona="p2", goals=["测试"]),
    ]
    eng = SimulationEngine(agents=agents, graph=None, total_rounds=2,
                           log_fn=lambda p, m: None, seed=42)
    re_eng = RuleEngine.from_domain("military")
    eng._quantified = True
    eng._rule_engine = re_eng
    eng._states = {"a1": re_eng.init_state("a1", "甲方"),
                   "a2": re_eng.init_state("a2", "乙方")}
    eng._persist_events = False
    eng._enable_narrate = False

    # fake LLM 决策：甲方作出强结果断言（"击溃"），乙方纯观察
    async def _fake_rq(self, agent, state, rule_engine, **kw):
        if agent.entity_id == "a1":
            return {"action_type": "attack", "target": "乙方", "intensity": 0.8,
                    "rationale": "发动决定性打击，击溃敌方防线"}
        return {"action_type": "observe", "target": "", "intensity": 0.2,
                "rationale": "观察局势变化"}

    monkeypatch.setattr(StrategicReasoner, "reason_quantified", _fake_rq)
    rnd = asyncio.run(eng.run_round(1))

    assert len(rnd.actions) == 2
    by_agent = {a.agent_id: a for a in rnd.actions}
    out_a1 = by_agent["a1"].metadata.get("outcome")
    out_a2 = by_agent["a2"].metadata.get("outcome")
    # 甲方：强结果断言被识别（verdict 取决于自身增量，但 strong_claim 必为 True）
    assert isinstance(out_a1, dict) and out_a1["strong_claim"] is True
    assert out_a1["verdict"] in ("overclaim", "consistent")
    # 乙方：无强断言 → neutral
    assert isinstance(out_a2, dict) and out_a2["verdict"] == "neutral"
    # 标记可 JSON 序列化（暂停快照/报告落盘硬契约）
    import json
    json.dumps([a.metadata for a in rnd.actions], ensure_ascii=False)
