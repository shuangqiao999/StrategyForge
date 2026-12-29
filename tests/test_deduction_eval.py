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
    score_from_payload,
)
from strategy_forge.engine.models import EntityState, SimulationAction, SimulationRound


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
