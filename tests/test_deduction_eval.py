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
9. 评估层审查修复：D1/D4 simulation_mode 感知（forecast 不再误报
   低报/模式错配，矛盾检测不受模式影响）+ D2 过度声称率精确分母
   （marked_claims，中性行动不稀释；旧 payload 退回旧分母保回测可比）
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


# ── 无指标层分叉（质量审查修复：叙事域结构性误罚）──

def test_narrative_session_metric_dims_excluded():
    """叙事域会话（states 恒空、无行动标记、决定性变化结构性为零）→ D2/D5 剔除。

    旧版对此类会话恒给 35/50（强断言必然"无背书"、零决定性变化是必然），
    quality 恒卡 54.5/"较差"毫无区分度——三个 forecast 会话实测即此病灶。
    """
    actions = [SimulationAction(agent_id="a", action_type="decision",
                                content="封锁霍尔木兹海峡完成")]
    rounds = [SimulationRound(round_number=i, actions=actions) for i in range(1, 14)]
    q = evaluate_deduction(rounds, {}, verdict=None,
                           pre_goals=["6个月后的世界局势"],
                           simulation_mode="forecast")
    names = {d["name"] for d in q["dimensions"]}
    assert "行动-指标耦合" not in names
    assert "机制效率" not in names
    assert "推演充分度" in names  # 替代维度顶上
    assert any("无量化指标层" in f for f in q["flags"])


def test_narrative_thin_session_flagged():
    """3 轮早收（覆盖单薄）→ 充分度低分 + 过早收敛告警。

    旧评分卡区分不出的恰是这种会话（与 13 轮会话同被误罚成 54.5）。
    """
    actions = [SimulationAction(agent_id="a", action_type="decision",
                                content="继续观察局势")]
    rounds = [SimulationRound(round_number=i, actions=actions) for i in (1, 2, 3)]
    q = evaluate_deduction(rounds, {}, verdict=None)
    d = _dim(q, "推演充分度")
    assert d["score"] == 50.0
    assert any("过早收敛" in f for f in d["flags"])


def test_score_from_payload_narrative_legacy_stats():
    """存量叙事 payload（action_stats 无 metric_layer/rounds_executed、
    无 final_states）→ 重评按同口径推断无指标层：D2/D5 剔除、充分度按
    converged_round 顶上（消除存量会话重评误罚）。"""
    payload = {
        "summary": "局势演进中……", "conclusion": "",
        "simulation_mode": "forecast",
        "goal_resolution": {"goals": ["6个月后的世界局势"], "converged": True,
                            "checks": 4, "converged_round": 3},
        "action_stats": {"total": 39, "strong_claims": 5, "decisive_changes": 0,
                         "marked": 0, "marked_claims": 0, "overclaims": 0},
    }
    q = score_from_payload(payload)
    names = {d["name"] for d in q["dimensions"]}
    assert "行动-指标耦合" not in names and "机制效率" not in names
    assert "推演充分度" in names
    assert _dim(q, "推演充分度")["score"] == 50.0  # converged_round=3 → 覆盖单薄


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
    assert stats["marked_claims"] == 1  # 仅"封锁完成"携带强断言（修复 #2 分母）
    assert stats["overclaims"] == 1


def test_d2_prefers_per_action_rate():
    """有逐行动标记时 D2 按过度声称率打分（90 → 35 线性）。

    审查修复 #2：分母 = 含强断言的标记行动（marked_claims）——2 个强
    断言行动全部过度声称 → rate 1.0 → 35.0。旧分母（全部标记行动，含
    2 个中性）会稀释为 2/4 → 62.5，掩盖"所有强断言都在过度声称"。
    """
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
    assert d2["score"] == 35.0
    assert any("过度声称" in f for f in d2["flags"])
    assert any("2/2" in f for f in d2["flags"])  # 分母精确到强断言行动


def test_d2_denominator_not_diluted_by_neutrals():
    """修复 #2：中性行动不再稀释过度声称率——1/2 过度声称应得 62.5，
    旧口径（1/10 全部标记）只会得 84.5，掩盖问题。"""
    def _act(content, verdict):
        return SimulationAction(agent_id="a", action_type="decision", content=content,
                                metadata={"outcome": {"strong_claim": verdict != "neutral",
                                                      "decisive": verdict == "consistent",
                                                      "verdict": verdict}})
    actions = [_act("打击完成", "overclaim"), _act("掌控局势", "consistent")]
    actions += [_act(f"观察态势{i}", "neutral") for i in range(8)]
    rounds = [SimulationRound(round_number=1, actions=actions)]
    q = evaluate_deduction(rounds, {}, verdict=None)
    d2 = _dim(q, "行动-指标耦合")
    # marked_claims=2, overclaims=1 → rate 0.5 → 90 - 27.5 = 62.5
    assert d2["score"] == 62.5
    assert any("1/2" in f for f in d2["flags"])


def test_d2_legacy_stats_fallback_denominator():
    """旧 payload action_stats 无 marked_claims 字段 → D2 退回旧分母
    （全部标记行动），历史回测分数保持可比（修复 #2 兼容性半边）。"""
    from strategy_forge.core.deduction_eval import _dim_action_metric
    legacy = {"total": 4, "strong_claims": 2, "decisive_changes": 0,
              "marked": 4, "overclaims": 2}  # 无 marked_claims 键
    r = _dim_action_metric(legacy)
    # 旧口径 2/4 → 90 - 27.5 = 62.5
    assert r["score"] == 62.5
    # 新数据全中性（marked_claims=0）：无从评估 → 中性高分、无告警
    all_neutral = {"total": 3, "strong_claims": 0, "decisive_changes": 0,
                   "marked": 3, "marked_claims": 0, "overclaims": 0}
    r2 = _dim_action_metric(all_neutral)
    assert r2["score"] == 90.0 and r2["flags"] == []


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


# ── 评估层审查修复：simulation_mode 感知（#1）──

def test_d1_forecast_mode_not_underreport():
    """修复 #1：forecast 模式下"叙事未提胜利、裁决有达标方"是设计行为
    （报告重心在回答核心问题，裁决作量化参照）——不再报"低报"；
    game 模式（默认）维持旧告警。矛盾检测不受模式影响。"""
    verdict = {"winners": ["A"], "eliminated": [],
               "entities": [{"entity_id": "a", "name": "A"}],
               "targets": {"strength": 60}}
    neutral_text = "各方力量持续博弈，局势尚未明朗"
    # game（默认）：叙事未提胜利 → 低报告警（旧语义）
    q_game = evaluate_deduction(rounds=[], states={}, verdict=verdict,
                                report_summary=neutral_text)
    assert _dim(q_game, "叙事-裁决一致性")["score"] == 70.0
    assert any("低报" in f for f in q_game["flags"])
    # forecast：同叙事 → 按设计高分、无低报告警
    q_fc = evaluate_deduction(rounds=[], states={}, verdict=verdict,
                              report_summary=neutral_text,
                              simulation_mode="forecast")
    assert _dim(q_fc, "叙事-裁决一致性")["score"] >= 85.0
    assert not any("低报" in f for f in q_fc["flags"])
    # forecast + 叙事称胜出 + 裁决无达标方 → 矛盾检测保留（E6 契约）
    verdict_nowin = {"winners": [], "eliminated": [],
                     "entities": [{"entity_id": "a", "name": "A"}],
                     "targets": {"strength": 60}}
    q_contra = evaluate_deduction(rounds=[], states={}, verdict=verdict_nowin,
                                  report_summary="A公司最终胜出",
                                  simulation_mode="forecast")
    assert _dim(q_contra, "叙事-裁决一致性")["score"] <= 40
    assert any("矛盾" in f for f in q_contra["flags"])


def test_d4_forecast_mode_match():
    """修复 #1：forecast 模式下 verdict 存在是设计使然（量化参照）——
    不再误报"模式错配"；game 模式/旧 payload 保持旧判定（见
    test_goal_mode_mismatch）。"""
    states = {"a": _state("a", {"strength": 80})}
    verdict = {"winners": ["A"], "eliminated": [],
               "entities": [{"entity_id": "a", "name": "A"}],
               "targets": {"strength": 60}}
    q_fc = evaluate_deduction(rounds=[], states=states, verdict=verdict,
                              pre_goals=["6个月后的世界局势"],
                              simulation_mode="forecast")
    assert not any("模式错配" in f for f in q_fc["flags"])
    assert any("模式匹配" in f for f in q_fc["flags"])
    assert _dim(q_fc, "目标-模式匹配")["score"] >= 85.0


def test_score_from_payload_respects_simulation_mode():
    """score_from_payload 读 payload 的 simulation_mode：新 payload 按
    实际运行模式重评；旧 payload（无此键）默认 game 保旧语义。"""
    payload = {
        "summary": "各方力量持续博弈，局势尚未明朗", "conclusion": "",
        "simulation_mode": "forecast",
        "verdict": {"winners": ["A"], "eliminated": [],
                    "entities": [{"entity_id": "a", "name": "A"}],
                    "targets": {"strength": 60}},
        "final_states": {"a": {"name": "A", "metrics": {"strength": 80},
                                "history": [], "alive": True}},
        "goal_resolution": {"goals": ["6个月后的世界局势"],
                            "converged": True, "checks": 1},
    }
    q = score_from_payload(payload)
    assert not any("模式错配" in f for f in q["flags"])
    assert not any("低报" in f for f in q["flags"])
    # 旧 payload 无 simulation_mode 键 → game 语义：描述性问题 + 裁决
    # → 模式错配告警 + 叙事未提胜利 → 低报告警（旧行为不变）
    legacy = dict(payload)
    legacy.pop("simulation_mode")
    q2 = score_from_payload(legacy)
    assert any("模式错配" in f for f in q2["flags"])
    assert any("低报" in f for f in q2["flags"])
