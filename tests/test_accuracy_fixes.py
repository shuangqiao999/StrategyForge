"""推演准确性修复回归测试。

覆盖：
1. ODE 疲劳恢复在 y=K 处不再归零（floor）
2. resolve_round 目标模糊解析（归一化/包含/多目标/未命中告警）
3. judge/health_score 剔除负向指标（fatigue 不再正向计分）
4. evaluate_auto_effects 的 metric_ownership 同名去重
5. FSM 非 command 态守卫交还 + handoff_stale_rounds 滞留交还
6. 空间初始化种子确定性
7. 种子指标模糊匹配（orchestrator.match_seed_metrics）
8. rules.json 全领域完整性（win_targets/negative_metrics/elimination/action_map/guard/gravity）
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

os.environ.setdefault("FORGE_PROVIDER", "lmstudio")
os.environ.setdefault("FORGE_EMBED_PROVIDER", "lmstudio")
# 让 rule_templates 从仓库 data/rule 加载（而非用户数据目录）
_REPO_RULE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "rule")
os.environ["FORGE_RULE_DIR"] = os.path.abspath(_REPO_RULE_DIR)

from strategy_forge.algorithms import ModuleContext, SpatialState
from strategy_forge.algorithms.fsm_module import FiniteStateMachineModule
from strategy_forge.algorithms.ode_module import _fatigue_recovery
from strategy_forge.engine.models import EntityState
from strategy_forge.engine.rule_engine import RuleEngine

# ── 1. ODE 疲劳恢复 floor ─────────────────────────────────────────────────

def test_fatigue_recovery_at_capacity_is_negative():
    values = np.array([100.0], dtype=np.float64)
    dy = _fatigue_recovery(values, {"_fatigue_rate": 0.05})
    assert dy[0] < 0, "y=K 处恢复率不得归零（旧版 (1-y/K) 项导致最疲劳实体无法恢复）"


def test_fatigue_recovery_zero_stays_zero():
    values = np.array([0.0], dtype=np.float64)
    dy = _fatigue_recovery(values, {"_fatigue_rate": 0.05})
    assert dy[0] == 0.0


def test_fatigue_recovery_floor_configurable():
    values = np.array([100.0], dtype=np.float64)
    dy = _fatigue_recovery(values, {"_fatigue_rate": 1.0, "_fatigue_floor": 0.5})
    # -1.0 * sqrt(100) * 0.5 = -5.0
    assert abs(dy[0] - (-5.0)) < 1e-9


# ── 2. resolve_round 目标模糊解析 ─────────────────────────────────────────

def _military_engine():
    return RuleEngine.from_domain("military")


def _two_states():
    st_a = EntityState(id="id_a", name="美国", domain="military",
                       metrics={"strength": 80, "morale": 70, "supply": 80,
                                "fatigue": 10, "leadership": 70})
    st_b = EntityState(id="id_b", name="中国", domain="military",
                       metrics={"strength": 80, "morale": 70, "supply": 80,
                                "fatigue": 10, "leadership": 70})
    return {"id_a": st_a, "id_b": st_b}


def test_resolve_round_exact_target():
    re = _military_engine()
    states = _two_states()
    name_to_id = {"美国": "id_a", "中国": "id_b"}
    deltas, _ = re.resolve_round(
        states, [{"actor_id": "id_b", "action_type": "attack",
                  "intensity": 1.0, "target": "美国"}], name_to_id,
        collect_interactions=True)
    assert "strength" in deltas.get("id_a", {})
    assert deltas["id_a"]["strength"] < 0


def test_resolve_round_parenthesized_target():
    """LLM 输出带括号/空格变体 → 归一化匹配，不再静默丢弃。"""
    re = _military_engine()
    states = _two_states()
    name_to_id = {"美国": "id_a", "中国": "id_b"}
    deltas = re.resolve_round(
        states, [{"actor_id": "id_b", "action_type": "attack",
                  "intensity": 1.0, "target": " 美国 "}], name_to_id)
    assert deltas.get("id_a", {}).get("strength", 0) < 0


def test_resolve_round_multi_target():
    """逗号分隔多目标 → 各自生效。"""
    re = _military_engine()
    states = _two_states()
    # 加一个第三实体以测试多目标
    st_c = EntityState(id="id_c", name="俄国", domain="military",
                       metrics={"strength": 80, "morale": 70, "supply": 80,
                                "fatigue": 10, "leadership": 70})
    states["id_c"] = st_c
    name_to_id = {"美国": "id_a", "中国": "id_b", "俄国": "id_c"}
    deltas, inters = re.resolve_round(
        states, [{"actor_id": "id_b", "action_type": "attack",
                  "intensity": 1.0, "target": "美国,俄国"}], name_to_id,
        collect_interactions=True)
    assert deltas.get("id_a", {}).get("strength", 0) < 0
    assert deltas.get("id_c", {}).get("strength", 0) < 0
    assert len(inters) == 2


def test_resolve_round_unresolved_target_warns(caplog):
    re = _military_engine()
    states = _two_states()
    name_to_id = {"美国": "id_a", "中国": "id_b"}
    import logging
    with caplog.at_level(logging.WARNING):
        deltas = re.resolve_round(
            states, [{"actor_id": "id_b", "action_type": "attack",
                      "intensity": 1.0, "target": "根本不存在的势力"}], name_to_id)
    assert "id_a" not in deltas or deltas.get("id_a", {}).get("strength", 0) >= 0
    # 自身效应仍生效，目标效应被丢弃且有告警
    assert deltas.get("id_b")
    assert any("无法唯一解析" in r.message for r in caplog.records)


# ── 3. judge / health_score 负向指标 ──────────────────────────────────────

def test_health_score_excludes_fatigue_penalty():
    re = _military_engine()
    fresh = EntityState(id="x", name="X", domain="military",
                        metrics={"strength": 80, "morale": 70, "supply": 80,
                                 "fatigue": 10, "leadership": 70})
    exhausted = EntityState(id="y", name="Y", domain="military",
                            metrics={"strength": 80, "morale": 70, "supply": 80,
                                     "fatigue": 100, "leadership": 70})
    assert re.health_score(fresh) > re.health_score(exhausted), \
        "疲劳 100 的实体得分必须低于疲劳 10（旧版全指标平均会反向计分）"


def test_judge_fallback_excludes_negative_metrics():
    re = _military_engine()
    low_fatigue = EntityState(id="x", name="X", domain="military",
                              metrics={"strength": 60, "morale": 60, "supply": 60,
                                       "fatigue": 5, "leadership": 60})
    high_fatigue = EntityState(id="y", name="Y", domain="military",
                               metrics={"strength": 60, "morale": 60, "supply": 60,
                                        "fatigue": 100, "leadership": 60})
    j1 = re.judge(low_fatigue, None)
    j2 = re.judge(high_fatigue, None)
    assert j1["win_score"] > j2["win_score"]


def test_judge_with_win_targets():
    re = _military_engine()
    st = EntityState(id="x", name="X", domain="military",
                     metrics={"strength": 80, "morale": 70, "supply": 80,
                              "fatigue": 10, "leadership": 70})
    j = re.judge(st, {"metrics": {"strength": 40, "morale": 40}, "threshold_logic": "all"})
    assert j["success"] is True
    assert j["win_score"] > 0.9


# ── 4. auto_effects 所有权去重 ────────────────────────────────────────────

def _pack_with_overlap():
    return {
        "domain": "test", "metrics": ["resources", "morale"],
        "initial_metrics": {"resources": 50, "morale": 50},
        "auto_effects": {
            "resource_depletion": {"condition": "resources < 80",
                                    "effects": {"resources": -5}},
            "morale_boost": {"condition": "morale < 80",
                             "effects": {"morale": 3}},
        },
        "modules": {
            "metric_ownership": {"resources": "ode"},
            "ode_engine": {"equations": {"resources": "resource_depletion"}},
        },
    }


def test_auto_effect_same_name_as_ode_equation_skipped():
    re = RuleEngine.from_custom(_pack_with_overlap())
    st = EntityState(id="x", name="X", domain="test",
                     metrics={"resources": 50, "morale": 50})
    out = re.evaluate_auto_effects({"x": st})
    # resources 被 ODE 同名方程演化 → auto 跳过；morale 不受影响
    assert "resources" not in out.get("x", {})
    assert out["x"]["morale"] == 3


def test_auto_effect_different_name_still_applies_for_ode_owned():
    """危机响应类（标签≠ODE 方程名）即使作用于 ode 指标也保留。"""
    pack = _pack_with_overlap()
    pack["auto_effects"]["crisis_drain"] = {"condition": "resources < 20",
                                            "effects": {"resources": -8}}
    re = RuleEngine.from_custom(pack)
    st = EntityState(id="x", name="X", domain="test",
                     metrics={"resources": 10, "morale": 50})
    out = re.evaluate_auto_effects({"x": st})
    assert out["x"]["resources"] == -8


def test_military_logistics_restock_applies():
    """军事域补给恢复阀门：supply 归 ODE 所有，但 restock 标签不同名 → 必须生效。"""
    re = _military_engine()
    st = EntityState(id="x", name="X", domain="military",
                     metrics={"strength": 50, "morale": 50, "supply": 20,
                              "fatigue": 30, "leadership": 50})
    out = re.evaluate_auto_effects({"x": st})
    assert out.get("x", {}).get("supply", 0) > 0, "supply<35 且 fatigue<50 应触发休整补给"


# ── 5. FSM 守卫/滞留交还 ──────────────────────────────────────────────────

def _fsm_ctx(states_arr, n=1):
    ctx = ModuleContext(round_number=1)
    ctx.arrays = {"strength": np.asarray(states_arr, dtype=np.float64)}
    ctx.spatial = SpatialState()
    ctx.spatial.init_from_dict([f"e{i}" for i in range(n)])
    return ctx


def test_guard_hands_off_non_command_state():
    """非 command 态（patrol）命中 guard → 交还 LLM（旧版只有 observe 态有守卫）。"""
    fsm = FiniteStateMachineModule()
    fsm.configure({
        "default_state": "patrol",
        "command_states": ["combat"],
        "observe_llm_guard": [{"metric": "strength", "op": "<", "threshold": 40}],
        "handoff_stale_rounds": 0,
        "transition_rules": [],
        "action_map": {"patrol": {"action_type": "invest", "intensity": 0.4}},
    })
    ctx = _fsm_ctx([20.0, 80.0], n=2)
    fsm.execute(ctx)
    actions = ctx.metadata["fsm.agent_actions"]
    assert actions[0] is None, "strength<40 的 patrol 实体应交还 LLM"
    assert actions[1] is not None and actions[1]["action_type"] == "invest"


def test_handoff_stale_rounds_releases_locked_state():
    """确定性态连续滞留 N 轮 → 交还 LLM，打破永久锁死。"""
    fsm = FiniteStateMachineModule()
    fsm.configure({
        "default_state": "patrol",
        "command_states": ["combat"],
        "observe_llm_guard": [],
        "handoff_stale_rounds": 3,
        "transition_rules": [],
        "action_map": {"patrol": {"action_type": "invest", "intensity": 0.4}},
    })
    blob = None
    for _ in range(3):
        ctx = _fsm_ctx([80.0])
        if blob is not None:
            ctx.metadata["fsm.state_blob"] = blob
        fsm.execute(ctx)
        blob = ctx.metadata["fsm.state_blob"]
    # 第 3 轮 stale==3 ≥ 3 → 交还
    assert blob["stale_counters"][0] == 3
    assert blob["agent_states"][0] == "patrol"


def test_stale_counter_persists_across_rounds():
    fsm = FiniteStateMachineModule()
    fsm.configure({
        "default_state": "patrol",
        "command_states": ["combat"],
        "observe_llm_guard": [],
        "handoff_stale_rounds": 10,
        "transition_rules": [],
        "action_map": {"patrol": {"action_type": "invest", "intensity": 0.4}},
    })
    blob = None
    for _ in range(5):
        ctx = _fsm_ctx([80.0])
        if blob is not None:
            ctx.metadata["fsm.state_blob"] = blob
        fsm.execute(ctx)
        blob = ctx.metadata["fsm.state_blob"]
    assert blob["stale_counters"][0] == 5


# ── 6. 空间初始化种子确定性 ───────────────────────────────────────────────

def test_spatial_init_seeded_deterministic():
    s1 = SpatialState()
    s1.init_from_dict(["a", "b", "c"], seed=42)
    s2 = SpatialState()
    s2.init_from_dict(["a", "b", "c"], seed=42)
    s3 = SpatialState()
    s3.init_from_dict(["a", "b", "c"], seed=43)
    assert np.array_equal(s1.positions, s2.positions), "同种子必须产生相同初始位置"
    assert not np.array_equal(s1.positions, s3.positions), "不同种子应产生不同位置"


# ── 7. 种子指标模糊匹配 ───────────────────────────────────────────────────

def test_match_seed_metrics_variants():
    from strategy_forge.engine.orchestrator import match_seed_metrics
    seed = {
        "美国(America)": {"strength": 90},   # 括号变体 → 归一化匹配
        "法国 联盟": {"strength": 40},        # 空格变体
        "不存在的实体": {"strength": 1},       # 无法匹配
    }
    agents = ["美国", "法国联盟", "英国"]
    matched, unmatched, missing = match_seed_metrics(seed, agents)
    assert matched.get("美国") == {"strength": 90}
    assert matched.get("法国联盟") == {"strength": 40}
    assert unmatched == ["不存在的实体"]
    assert missing == ["英国"]


def test_match_seed_metrics_exact_wins():
    from strategy_forge.engine.orchestrator import match_seed_metrics
    seed = {"美国": {"strength": 90}, "美国(旧)": {"strength": 10}}
    matched, unmatched, missing = match_seed_metrics(seed, ["美国"])
    # 精确匹配优先；"美国(旧)" 归一化后不等于 "美国"，包含匹配需唯一——
    # "美国(旧)" 归一化为 "美国旧"，包含 "美国" → 但精确已命中，跳过
    assert matched.get("美国") == {"strength": 90}


# ── 8. rules.json 全领域完整性 ────────────────────────────────────────────

_VIRTUAL = {"distance_to_enemy", "distance_to_ally", "distance_to_nearest_entity", "streak"}


def _load_rules():
    with open(os.path.abspath(_REPO_RULE_DIR) + os.sep + "rules.json", encoding="utf-8") as f:
        return json.load(f)


def test_rules_json_domain_integrity():
    rules = _load_rules()
    assert len(rules) >= 8
    for dom, pack in rules.items():
        if not isinstance(pack, dict):
            continue
        metrics = set(pack.get("metrics", []))
        # win_targets 指标必须存在
        wt = pack.get("win_targets", {}).get("metrics", {})
        for m in wt:
            assert m in metrics, f"{dom}: win_targets 指标 {m} 不在 metrics"
        # negative_metrics 必须是子集
        for m in pack.get("negative_metrics", []):
            assert m in metrics, f"{dom}: negative_metrics {m} 不在 metrics"
        # elimination 权重键必须在 metrics，权重和≈1
        elim = pack.get("elimination", {})
        if elim.get("mode") == "weighted_score":
            weights = elim.get("weights", {})
            assert weights, f"{dom}: elimination 缺 weights"
            for m in weights:
                assert m in metrics, f"{dom}: elimination 权重键 {m} 不在 metrics"
            total = sum(weights.values())
            assert abs(total - 1.0) < 0.01, f"{dom}: 权重和 {total} ≠ 1"
            for m in elim.get("hard_core", {}):
                assert m in metrics, f"{dom}: hard_core {m} 不在 metrics"
        # FSM action_map 的 action_type 必须在 actions 中
        fsm = (pack.get("modules", {}).get("finite_state_machine", {}) or {})
        actions = {a if isinstance(a, str) else a.get("name") for a in pack.get("actions", [])}
        for state, act in (fsm.get("action_map", {}) or {}).items():
            if isinstance(act, dict):
                at = act.get("action_type")
                assert at in actions or at == "observe", \
                    f"{dom}: action_map[{state}] 的 {at} 不在 actions"
        # FSM guard 指标必须在 metrics
        for g in fsm.get("observe_llm_guard", []) or []:
            assert g.get("metric") in metrics, f"{dom}: guard 指标 {g.get('metric')} 不在 metrics"
        # 物理引擎重力必须为 0（抽象域禁止自由落体）
        phys = pack.get("modules", {}).get("physics_engine", {}) or {}
        if phys:
            assert float(phys.get("gravity", 9.8)) == 0.0, \
                f"{dom}: physics gravity 应为 0，实际 {phys.get('gravity')}"
        # 转移规则条件指标合法性
        for rule in fsm.get("transition_rules", []) or []:
            for m in (rule.get("condition", {}) or {}):
                assert m in metrics or m in _VIRTUAL, \
                    f"{dom}: 转移条件指标 {m} 不在 metrics"


def test_military_recovery_valve_exists():
    """军事域必须有补给恢复通道 + patrol 恢复动作（防锁死）。"""
    rules = _load_rules()
    m = rules["military"]
    fsm = m["modules"]["finite_state_machine"]
    assert fsm["action_map"]["patrol"]["action_type"] == "invest"
    assert "logistics_restock" in m["auto_effects"]
    # 与 ODE 同名的旧自动效应必须已移除（双重结算）
    assert "fatigue_recovery" not in m["auto_effects"]
    assert fsm.get("observe_llm_guard"), "军事域必须配置 LLM 交还守卫"
    assert fsm.get("handoff_stale_rounds", 0) > 0


def test_seed_pipeline_end_to_end_deterministic():
    """同种子两次 build_context + FSM 执行 → 状态与空间完全一致（可复现性）。"""
    from strategy_forge.algorithms.module_utils import build_context

    re = _military_engine()
    states = _two_states()
    entity_ids = ["id_a", "id_b"]

    def run_once():
        ctx = build_context(states, re, entity_ids, 1, spatial_seed=777)
        pos1 = ctx.spatial.positions.copy()
        fsm = FiniteStateMachineModule()
        fsm.configure(dict(re.pack["modules"]["finite_state_machine"]))
        fsm.execute(ctx)
        return pos1, list(ctx.metadata["fsm.agent_states"]), ctx.metadata["fsm.agent_actions"]

    p1, s1, a1 = run_once()
    p2, s2, a2 = run_once()
    assert np.array_equal(p1, p2)
    assert s1 == s2
    assert [None if x is None else x.get("action_type") for x in a1] == \
           [None if x is None else x.get("action_type") for x in a2]


# ── 9. 量化模块链集成冒烟（复现 simulator 轮循环，无 LLM）──────────────────

def test_quantified_round_loop_integration():
    """军事域 6 轮量化循环：模块链 + FSM 动作 + resolve_round + auto 效应联动。

    验证：
    - 管线（FSM→ODE→physics）执行不崩溃，指标保持在 [0,100]
    - patrol 态产生 invest 确定性动作（恢复阀门）
    - handoff_stale_rounds=4 后动作交还 LLM（None）——锁死已打破
    - 同种子两次运行结果完全一致（可复现）
    """
    from strategy_forge.algorithms.module_utils import (
        apply_context_results,
        build_context,
        build_module_chain,
        rekey_fsm_blob,
    )

    re = _military_engine()
    entity_ids = ["id_a", "id_b"]
    modules = build_module_chain(re)
    assert modules, "军事域应配置算法模块链"

    def run_loop(seed: int):
        states = _two_states()
        prev_spatial = None
        prev_blob = None
        action_log: list[list] = []
        stale_log: list[list[int]] = []
        for rnd in range(1, 7):
            ctx = build_context(states, re, entity_ids, rnd,
                                prev_spatial=prev_spatial,
                                prev_fsm_state=prev_blob,
                                spatial_seed=seed)
            for mod in modules:
                ctx = mod.execute(ctx)
            apply_context_results(ctx, states, entity_ids, re)
            prev_spatial = ctx.spatial
            fsm_blob = ctx.metadata.get("fsm.state_blob")
            if fsm_blob is not None:
                prev_blob = rekey_fsm_blob(fsm_blob, entity_ids)
                stale_log.append([prev_blob["stale_counters"].get(e, 0) for e in entity_ids])
            acts = ctx.metadata.get("fsm.agent_actions", [])
            action_log.append([None if a is None else a.get("action_type") for a in acts])

            # 决策部分：FSM 确定性动作 → resolve_round + auto 效应 → 批量应用
            decisions = []
            for i, eid in enumerate(entity_ids):
                if i < len(acts) and acts[i] is not None:
                    decisions.append({"actor_id": eid,
                                      "action_type": acts[i]["action_type"],
                                      "intensity": acts[i]["intensity"],
                                      "target": acts[i].get("target", "")})
            snapshot = {eid: EntityState(id=eid, name=st.name, domain=st.domain,
                                         metrics=dict(st.metrics), history=[])
                        for eid, st in states.items()}
            name_to_id = {st.name: eid for eid, st in states.items()}
            deltas = re.resolve_round(snapshot, decisions, name_to_id)
            auto = re.evaluate_auto_effects(snapshot)
            for eid in entity_ids:
                st = states[eid]
                merged = dict(auto.get(eid, {}))
                for m, v in deltas.get(eid, {}).items():
                    merged[m] = merged.get(m, 0.0) + v
                for m, v in merged.items():
                    st.metrics[m] = max(0.0, min(100.0, st.metrics.get(m, 0.0) + float(v)))
            # 指标范围 sanity
            for st in states.values():
                for m, v in st.metrics.items():
                    assert -1e-6 <= v <= 100.0 + 1e-6, f"round {rnd}: {m}={v} 越界"
        return states, action_log, stale_log

    states_a, log_a, stale_a = run_loop(seed=2024)
    states_b, log_b, _ = run_loop(seed=2024)

    # 可复现性：同种子 → 相同动作序列与最终指标
    assert log_a == log_b
    for eid in entity_ids:
        assert states_a[eid].metrics == states_b[eid].metrics

    # patrol → invest 恢复动作应出现（旧版 maneuver 无恢复能力）
    flat = [a for row in log_a for a in row]
    assert "invest" in flat, f"patrol 态应产生 invest 动作: {log_a}"

    # 首轮滞留计数=1（无 blob 视为刚进入），随后逐轮递增
    assert stale_a[0] == [1, 1], f"首轮 stale 应为 1: {stale_a[0]}"
    # handoff_stale_rounds=4：状态不变时第 4 轮起 stale≥4 → 动作交还 LLM（None）。
    # 初始指标高位（strength/supply=80）+ invest 恢复，6 轮内不应触发 combat 转移，
    # 故必须观察到交还——证明"永久锁死"已打破。
    assert any(a is None for row in log_a for a in row), \
        f"6 轮内应触发 stale 交还（handoff_stale_rounds=4）: actions={log_a}, stale={stale_a}"


def test_quantified_round_loop_different_seed_diverges():
    """不同空间种子 → 初始散布不同（除非显式指定位置）；验证种子确实生效。"""
    from strategy_forge.algorithms.module_utils import build_context

    re = _military_engine()
    # 军事域无 initial_positions → 自动散布，种子应改变位置
    s1 = _two_states()
    s2 = _two_states()
    ctx1 = build_context(s1, re, ["id_a", "id_b"], 1, spatial_seed=1)
    ctx2 = build_context(s2, re, ["id_a", "id_b"], 1, spatial_seed=2)
    assert not np.array_equal(ctx1.spatial.positions, ctx2.spatial.positions)


# ── 9. 规则包继承合并/条件绑定/批量路径/暂停恢复（31 项诊断修复回归） ──────

ALL_DOMAINS = ["military", "business", "politics", "ecology", "urban",
               "tech", "info_war", "geo_strategy"]


def _engine(domain: str):
    return RuleEngine.from_domain(domain)


def test_all_domains_initial_state_alive():
    """各域初值必须 is_alive——geo 曾因继承混入幽灵 hard_core/weights 初值即判出局"""
    for dom in ALL_DOMAINS:
        eng = _engine(dom)
        st = eng.init_state("e0", "测试")
        assert eng.is_alive(st), f"{dom} 初值即出局"


def test_elimination_weights_normalized_no_ghosts():
    """elimination weights 和=1 且无幽灵键（_prune_pack_metrics 清洗 + _deep_merge 整体覆盖）"""
    for dom in ALL_DOMAINS:
        eng = _engine(dom)
        elim = eng.pack.get("elimination", {})
        if elim.get("mode") != "weighted_score":
            continue
        wsum = sum(elim.get("weights", {}).values())
        assert abs(wsum - 1.0) < 0.01, f"{dom} elimination weights 和={wsum:.3f} ≠ 1"
        metrics = set(eng.metrics())
        ghosts = [m for m in elim.get("weights", {}) if m not in metrics]
        assert not ghosts, f"{dom} elimination weights 幽灵键 {ghosts}"
        ghosts_h = [m for m in (elim.get("hard_core", {}) or {}) if m not in metrics]
        assert not ghosts_h, f"{dom} elimination hard_core 幽灵键 {ghosts_h}"


def test_no_ghost_metrics_in_effects():
    """auto/self/target/delay effects 清洗后不得含 metrics 白名单外的幽灵指标"""
    for dom in ALL_DOMAINS:
        eng = _engine(dom)
        metrics = set(eng.metrics())

        def _check(effects, where, metrics=metrics, dom=dom):
            # 默认参数绑定循环变量（消除 B023 晚绑定隐患；本函数虽在同轮内
            # 立即调用，显式绑定更稳）
            for m in effects:
                assert m in metrics or str(m).startswith("_"), \
                    f"{dom}.{where} 幽灵指标 {m}"

        for label, cfg in (eng.pack.get("auto_effects", {}) or {}).items():
            _check(cfg.get("effects", {}) or {}, f"auto_effects[{label}]")
        for act, cfg in (eng.pack.get("self_effects", {}) or {}).items():
            _check(cfg, f"self_effects[{act}]")
        for act, cfg in (eng.pack.get("target_effects", {}) or {}).items():
            _check(cfg, f"target_effects[{act}]")
        for act, cfg in (eng.pack.get("delay_effects", {}) or {}).items():
            _check(cfg.get("effects", {}) or {}, f"delay_effects[{act}]")


def test_delay_effects_nested_format():
    """delay_effects 必须为嵌套 {delay, effects} 格式（扁平格式与 schedule_delays 不兼容）"""
    for dom in ALL_DOMAINS:
        eng = _engine(dom)
        for act, cfg in (eng.pack.get("delay_effects", {}) or {}).items():
            assert "delay" in cfg and "effects" in cfg, \
                f"{dom}.delay_effects[{act}] 非嵌套格式: {list(cfg.keys())}"


def test_conditional_effects_explicit_action_binding():
    """conditional_effects 必须带显式 action 绑定，绑定动作存在于该域 actions（或 '*'）"""
    for dom in ALL_DOMAINS:
        eng = _engine(dom)
        actions = set(eng.actions())
        for key, cfg in (eng.pack.get("conditional_effects", {}) or {}).items():
            bound = cfg.get("action")
            assert isinstance(bound, str) and bound, \
                f"{dom}.{key} 缺少显式 action 绑定"
            assert bound == "*" or bound in actions, \
                f"{dom}.{key} 绑定动作 {bound!r} 不存在"


def test_geo_conditional_bindings_reachable():
    """geo 自有条件规则经显式绑定可触达（旧版 key.startswith 前缀匹配下全是死规则）"""
    eng = _engine("geo_strategy")
    # tech_catchup_bonus: tech_investment 且 tech_lead<50 触发
    st = eng.init_state("e1", "测试国")
    st.apply_deltas({"tech_lead": -10}, 0, {})  # 50→40 < 50
    self_d, _ = eng.compute_deltas("tech_investment", 1.0, None, state=st)
    assert self_d.get("tech_lead", 0) > 12, "tech_catchup_bonus 未触发"
    # offensive_weariness: military_offensive 且 fatigue>65 触发
    st2 = eng.init_state("e1", "测试国")
    st2.apply_deltas({"fatigue": 60}, 0, {})  # 10→70 > 65
    self_d2, _ = eng.compute_deltas("military_offensive", 1.0, None, state=st2)
    assert self_d2.get("morale", 0) < -5, "offensive_weariness 未触发"


def test_cross_domain_action_no_leak():
    """military 的 invest 不得触发 tech 的 invest_rd_catchup（旧版前缀匹配双命中歧义叠加）"""
    eng = _engine("military")
    st = eng.init_state("e1", "测试军")
    self_d, _ = eng.compute_deltas("invest", 1.0, None, state=st)
    assert "tech_lead" not in self_d


def test_rule_engine_pack_isolation():
    """RuleEngine 必须 deepcopy 模板：单实例 pack 修改不得泄漏到其他实例"""
    e1 = _engine("military")
    e2 = _engine("military")
    e1.pack["self_effects"]["attack"] = {"__ghost__": 999}
    assert "__ghost__" not in e2.pack["self_effects"].get("attack", {}), \
        "pack 修改跨实例泄漏（模板未 deepcopy）"


def test_geo_ode_engine_in_modules():
    """geo 的 ode_engine 必须在 modules 内（顶层 ode_engine 会被模块链忽略）"""
    eng = _engine("geo_strategy")
    ode = (eng.pack.get("modules", {}) or {}).get("ode_engine", {}) or {}
    eqs = ode.get("equations", {}) or {}
    assert eqs.get("energy_resource") == "resource_depletion"
    assert eqs.get("grain_resource") == "logistic"


def test_win_targets_distinguishable():
    """win 目标不得低于初值的 60%（旧值全部远低于初值 → 胜负无区分度）"""
    for dom in ALL_DOMAINS:
        eng = _engine(dom)
        wt = (eng.pack.get("win_targets", {}) or {}).get("metrics", {})
        assert wt, f"{dom} 无 win_targets"
        initial = eng.pack.get("initial_metrics", {})
        for m, t in wt.items():
            iv = float(initial.get(m, 0))
            if iv > 0:
                assert float(t) >= iv * 0.6, \
                    f"{dom}.{m} win 目标 {t} < 初值 {iv} 的 60%，无区分度"


# ── 10. bulk 路径语义对齐（history/淘汰锁定/钳制） ─────────────────────────

def test_bulk_apply_deltas_history_and_dead_lock():
    """bulk 路径必须写 history、跳过死实体结算、默认钳制 [0,100]（与逐实体路径一致）"""
    from strategy_forge.engine.simulator import _bulk_apply_deltas

    eng = _engine("military")
    states = {f"e{i}": eng.init_state(f"e{i}", f"unit{i}") for i in range(3)}
    dead = {"e1"}
    def is_alive_fn(st):
        return st.id not in dead
    deltas = {
        "e0": {"strength": -10},
        "e1": {"strength": -50},   # 死实体：应跳过
        "e2": {"strength": -200},  # 钳制：100-200 → 0
    }
    _bulk_apply_deltas(states, deltas, eng.ranges(), eng.metrics(),
                       round_number=5, is_alive_fn=is_alive_fn)
    # e0：正常结算 + history
    assert abs(states["e0"].metrics["strength"] - 90.0) < 1e-6
    assert any(h["metric"] == "strength" and h["round"] == 5 for h in states["e0"].history), \
        "bulk 路径未写 history"
    # e1：死实体指标不变（淘汰锁定）
    assert states["e1"].metrics["strength"] == 100.0, "死实体被结算（淘汰未锁定）"
    assert not states["e1"].history
    # e2：钳制到 0
    assert states["e2"].metrics["strength"] == 0.0


def test_bulk_matches_per_entity_path():
    """同输入下 bulk 与逐实体路径的最终 metrics 一致（默认钳制语义统一）"""
    from strategy_forge.engine.simulator import _bulk_apply_deltas

    eng = _engine("military")
    metric_names = eng.metrics()
    ranges = eng.ranges()
    deltas = {f"e{i}": {"strength": -150.0 + i * 10, "morale": -30} for i in range(20)}

    bulk_states = {f"e{i}": eng.init_state(f"e{i}", f"u{i}") for i in range(20)}
    _bulk_apply_deltas(bulk_states, deltas, ranges, metric_names, round_number=1)

    entity_states = {f"e{i}": eng.init_state(f"e{i}", f"u{i}") for i in range(20)}
    for eid, d in deltas.items():
        entity_states[eid].apply_deltas(d, 1, ranges)

    for eid in entity_states:
        assert bulk_states[eid].metrics == entity_states[eid].metrics, \
            f"{eid} bulk 与逐实体路径结果不一致"


# ── 11. 暂停恢复：phase4 不得用初值重建已恢复状态 ─────────────────────────

def _make_orch(rule_engine, states, store):
    """构造仅含 _phase4_simulation 所需属性的最小 orchestrator 实例"""
    import asyncio
    from unittest import mock

    from strategy_forge.engine.models import (
        DeductionAgentProfile,
        DeductionSession,
        SimulationRound,
    )
    from strategy_forge.engine.orchestrator import DeductionOrchestrator

    captured: dict = {}

    class FakeEngine:
        def __init__(self, **kwargs):
            captured.update(kwargs)
            self._personality_log = []

        async def run_round(self, rnd):
            return SimulationRound(round_number=rnd, actions=[])

    class FakeStore:
        def get(self, sid):
            return store.get(sid)

        def update(self, sid, **kw):
            pass

    orch = object.__new__(DeductionOrchestrator)
    orch.session = DeductionSession(id="s-test", title="t", source_material="mat",
                                    total_rounds=2)
    orch.store = FakeStore()
    orch.graph = None
    orch._rule_engine = rule_engine
    orch._states = states
    orch._agents = [DeductionAgentProfile(entity_id="e0", name="unit0", persona="p")]
    orch._log = lambda p, m: None
    orch._cancel = None
    orch._preprocessor = None
    orch._pre_goals = []
    orch._quick_mode = False  # phase4 自适应轮数解析需要（_resolve_total_rounds）
    orch._enable_narrate = False
    orch._enable_multi_action = False
    orch._max_actions = 3
    orch._weather = ""
    orch._terrain = ""
    orch._max_concurrent = None
    orch._resume_start_round = 0
    orch._fsm_override_store = None
    orch._round_callback = None

    import strategy_forge.algorithms.module_utils as mu_mod
    import strategy_forge.engine.simulator as sim_mod
    with mock.patch.object(sim_mod, "SimulationEngine", FakeEngine), \
         mock.patch.object(mu_mod, "build_module_chain", return_value=[]):
        asyncio.run(orch._phase4_simulation())
    return captured


def test_phase4_resume_preserves_restored_states():
    """暂停恢复：self._states 已从快照还原时，phase4 必须沿用（旧版无条件重建→指标回退初值）"""
    eng = _engine("military")
    restored = {"e0": eng.init_state("e0", "unit0")}
    restored["e0"].metrics["strength"] = 50.0  # 已推演若干轮后的状态
    captured = _make_orch(eng, restored, store={})
    passed = captured.get("states")
    assert passed is restored, "phase4 未使用已恢复的 states"
    assert passed["e0"].metrics["strength"] == 50.0, "恢复的指标被初值重建回退"


def test_phase4_fresh_build_applies_seed_metrics():
    """全新推演：states 为空时从初值+种子指标构建（种子覆盖生效）"""
    eng = _engine("military")
    store = {"s-test": {"config_json": {"seed_metrics": {"unit0": {"strength": 88}}}}}
    captured = _make_orch(eng, {}, store=store)
    passed = captured.get("states")
    assert passed and "e0" in passed
    assert passed["e0"].metrics["strength"] == 88.0, "种子指标覆盖未生效"


# ── 12. 信任矩阵：中文关键词 + 实体级目标覆盖 ─────────────────────────────

def test_reasoner_trust_keywords_chinese():
    """信任情感检测必须覆盖中文（旧版仅英文关键词，中文推演中永不命中）"""
    from strategy_forge.engine.models import DeductionAgentProfile  # noqa: F401
    from strategy_forge.engine.strategic_reasoner import StrategicReasoner

    r1 = StrategicReasoner(candidate_count=3)
    r1.record_interaction("e1", "e2", "reply", "我方完全支持你的立场，愿意提供援助")
    assert r1.get_trust("e1", "e2") > 0, "中文正向内容未更新信任矩阵"

    r2 = StrategicReasoner(candidate_count=3)
    r2.record_interaction("e1", "e2", "reply", "我方坚决反对你的行动，并实施制裁")
    assert r2.get_trust("e1", "e2") < 0, "中文负向内容未更新信任矩阵"


def test_reasoner_per_agent_goals_override():
    """优化器实体级目标覆盖：己方实体拿到场景 directive，对手回退全局（空）"""
    from strategy_forge.engine.models import DeductionAgentProfile
    from strategy_forge.engine.strategic_reasoner import StrategicReasoner

    r = StrategicReasoner(candidate_count=3, immutable_goals=[],
                          per_agent_goals={"e1": ["方案 directive A"]})
    own = DeductionAgentProfile(entity_id="e1", name="己方", persona="p")
    foe = DeductionAgentProfile(entity_id="e2", name="对手", persona="p")
    assert r._effective_goals(own) == ["方案 directive A"]
    assert r._effective_goals(foe) == [], "对手不应获得场景 directive"


def test_flat_delay_effects_normalized():
    """遗留扁平 delay_effects 经 _prune_pack_metrics 必须归一化为嵌套格式
    （调度端只识别 {delay, effects}，否则延迟效应被静默丢弃）"""
    eng = _engine("military")
    # 注入扁平格式遗留条目：tech_lead 为跨域幽灵键（military 无此指标）应被剔除
    eng.pack["delay_effects"]["legacy_probe"] = {"delay": 2, "strength": 5, "tech_lead": 9}
    eng._prune_pack_metrics()
    cfg = eng.pack["delay_effects"]["legacy_probe"]
    assert isinstance(cfg.get("effects"), dict), f"未归一化为嵌套格式: {cfg}"
    assert cfg.get("delay") == 2 and cfg.get("effects") == {"strength": 5}, \
        f"归一化结果错误: {cfg}"


# ── 13. 谍报授予 + 信任矩阵更新（T1 因果链修复回归） ──────────────────────

def _bare_engine(name_to_id: dict[str, str]):
    """构造仅含 _grant_intel_bonuses/_update_reputation_after_round 所需属性的
    SimulationEngine 实例（绕过完整 __init__ 的 graph/LLM 依赖）"""
    from strategy_forge.engine.simulator import SimulationEngine
    from strategy_forge.engine.strategic_reasoner import StrategicReasoner

    eng = object.__new__(SimulationEngine)
    eng._name_to_id = dict(name_to_id)
    eng._intel_bonuses = {}
    eng._log = lambda p, m: None
    eng.reasoner = StrategicReasoner(candidate_count=1)
    return eng


def test_intel_bonus_granted_on_exposed_interaction():
    """谍报三重失效修复回归：决策 target 为名称、interactions target 为 id，
    归一化后命中 _intel_exposed → 授予信息优势（旧版永不授予）"""
    eng = _bare_engine({"甲": "e1", "乙": "e2"})
    states = {"e1": object(), "e2": object()}  # 仅需键存在性校验
    decisions = [{"actor_id": "e1", "action_type": "intel_gather", "target": "乙"}]
    inter_by_actor = {"e1": [{"actor": "e1", "target": "e2",
                               "deltas": {"_intel_exposed": 1, "supply": -8}}]}
    eng._grant_intel_bonuses(decisions, states, inter_by_actor)
    assert eng._intel_bonuses.get("e1", {}).get("乙") == 2.0, \
        f"信息优势未授予: {eng._intel_bonuses}"
    # 累积有上限 5.0
    for _ in range(4):
        eng._grant_intel_bonuses(decisions, states, inter_by_actor)
    assert eng._intel_bonuses["e1"]["乙"] == 5.0, "上限 5.0 未生效"
    # 无 _intel_exposed 标记的交互不授予
    eng2 = _bare_engine({"甲": "e1", "乙": "e2"})
    eng2._grant_intel_bonuses(decisions, states,
                              {"e1": [{"actor": "e1", "target": "e2", "deltas": {"supply": -8}}]})
    assert not eng2._intel_bonuses, "误授予（交互无 intel_exposed 标记）"


def test_intel_bonus_multitarget_separators():
    """多目标分隔符（中文逗号/顿号/分号）切分后逐一归一化"""
    eng = _bare_engine({"甲": "e1", "乙": "e2", "丙": "e3"})
    states = {"e1": object(), "e2": object(), "e3": object()}
    decisions = [{"actor_id": "e1", "action_type": "intel_gather", "target": "乙、丙"}]
    inter_by_actor = {"e1": [
        {"actor": "e1", "target": "e2", "deltas": {"_intel_exposed": 1}},
        {"actor": "e1", "target": "e3", "deltas": {"_intel_exposed": 1}},
    ]}
    eng._grant_intel_bonuses(decisions, states, inter_by_actor)
    assert eng._intel_bonuses.get("e1", {}).get("乙") == 2.0
    assert eng._intel_bonuses.get("e1", {}).get("丙") == 2.0


def test_reputation_updates_trust_matrix_keys():
    """信任更新键约定回归：[actor_eid][target_name] 主键 + (target_eid, actor_name)
    对称更新；target 为名称或 id 均可解析（旧版 id/name 反向比较恒失败）"""
    n2i = {"甲": "e1", "乙": "e2"}
    eng = _bare_engine(n2i)
    # target 为名称（LLM 常见输出）
    eng._update_reputation_after_round(
        [{"actor_id": "e1", "action_type": "attack", "target": "乙", "intensity": 1.0}], n2i)
    assert eng.reasoner.get_trust("e1", "乙") < -2.0, "名称 target 未更新信任"
    # 对称更新：(e2, 甲) 获 0.6 倍负向
    assert eng.reasoner.get_trust("e2", "甲") < 0, "对称更新缺失"
    # target 为实体 id 亦可解析
    eng._update_reputation_after_round(
        [{"actor_id": "e1", "action_type": "diplomacy", "target": "e2", "intensity": 1.0}], n2i)
    assert eng.reasoner.get_trust("e1", "乙") > -2.0, "id target 未更新信任（应为正向修正）"
    # 未知 target 静默跳过不抛错
    eng._update_reputation_after_round(
        [{"actor_id": "e1", "action_type": "attack", "target": "不存在者", "intensity": 1.0}], n2i)
