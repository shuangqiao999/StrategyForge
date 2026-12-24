"""第二轮审计（算法模块）回归测试。

覆盖：
1.  [P0] physics 碰撞接近判据（rel_v_n 符号）：相向碰撞速度交换/动量守恒/不穿透；
      分离中不受冲量（旧版反向吸引）
2.  [P1] 静态爆炸源单次施加（build_context 不再重复注入 trigger_explosion）；
      动态 trigger_explosion 仍被正常消费
3.  [P1] box_size 从规则包读取 + 虚拟距离阈值 vs 盒对角线可达性告警
4.  [P1] opinion target_metrics 按 metric_ownership 过滤 ode 所有指标（双重演化）
5.  [P2] fsm 未知比较符 → False；构建期 op/阈值校验；随包 rules.json 不误伤
6.  [P2] _resolve_opponent_metric 负索引防护
7.  [P2] polarization 敌我自动划分互斥（ally = enemy 补集）
8.  [P2] FSM 同轮快照转移（无链式多跳），streak 语义保留
9.  [P2] optimizer _judge_quantified 两遍匹配（空名陷阱）
10. [P2] optimizer 同名场景独立统计（索引分组）+ 种子键含 directive 哈希
11. [P2] optimizer 权重归一化（max(1,·) 修复）
12. [P2] ODE _dt 真实注入（Euler 用 sub_dt；旧版死键）
13. [P2] pollution/resource 非负钳制
14. [P2] opinion weighted=true 而 relation_weights 缺失/形状不符 → warning + 退化
15. [P2] dynamics 关闭时 forces 不跨轮累积；dynamics 开启时跨轮消费语义不变
16. [P2] pipeline order 未知模块名 warning
"""
import json
import logging
import os
import sys
import zlib
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))

from strategy_forge.algorithms import ModuleContext, SpatialState
from strategy_forge.algorithms.fsm_module import FiniteStateMachineModule
from strategy_forge.algorithms.opinion_dynamics import OpinionDynamicsModule
from strategy_forge.algorithms.physics_module import PhysicsModule

# ── 公共辅助 ─────────────────────────────────────────────────────────────────

class _FakeRE:
    """模仿 RuleEngine 的 .pack 接口子集。"""

    def __init__(self, pack):
        self.pack = pack


def _spatial(positions, velocities=None, masses=None, radii=None):
    n = len(positions)
    sp = SpatialState()
    sp.positions = np.array(positions, dtype=np.float64)
    sp.velocities = np.array(
        velocities if velocities is not None else [[0.0, 0.0, 0.0]] * n, dtype=np.float64)
    sp.masses = np.array(masses if masses is not None else [1.0] * n, dtype=np.float64)
    sp.radii = np.array(radii if radii is not None else [0.5] * n, dtype=np.float64)
    sp.forces = np.zeros((n, 3), dtype=np.float64)
    return sp


def _flat_ctx(n=1, arrays=None, spatial=None):
    ctx = ModuleContext(dt=1.0)
    ctx.arrays = arrays if arrays is not None else {"strength": np.full(n, 50.0)}
    ctx.spatial = spatial if spatial is not None else _spatial([[0.0, 0.0, 0.0]] * n)
    return ctx


def _states_for(eids):
    return {e: SimpleNamespace(metrics={}) for e in eids}


# ── 1. P0 碰撞接近判据 ───────────────────────────────────────────────────────

class TestCollisionApproachCriterion:
    def test_headon_elastic_equal_mass_exchanges_velocity(self):
        """等质量 e=1 相向碰撞 → 速度交换、动量守恒（旧版相向无冲量 → 穿透）。"""
        p = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
        v = np.array([[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]])
        m = np.array([1.0, 1.0])
        PhysicsModule._collision_response(p, v, m, 0, 1, p[0] - p[1], 1.0, 1.0, 1.0)
        # 动量守恒
        assert np.allclose(m[0] * v[0] + m[1] * v[1], 0.0, atol=1e-12)
        # 等质量 + e=1 → 速度交换（各自反弹，不再相向穿透）
        assert np.allclose(v[0], [-1.0, 0.0, 0.0], atol=1e-12)
        assert np.allclose(v[1], [1.0, 0.0, 0.0], atol=1e-12)

    def test_approaching_overlap_resolved_no_reapproach(self):
        """重叠 + 相向：位置修正消除重叠，速度修正后不再接近，动量守恒。"""
        sp = _spatial([[0.0, 0.0, 0.0], [0.8, 0.0, 0.0]],
                      velocities=[[2.0, 0.0, 0.0], [-2.0, 0.0, 0.0]],
                      masses=[1.0, 1.0], radii=[0.5, 0.5])
        ctx = ModuleContext(dt=1.0, spatial=sp, arrays={"x": np.zeros(2)})
        phys = PhysicsModule()
        phys.configure({"subsystems": ["collision"], "collision_elasticity": 0.5})
        phys.execute(ctx)
        p, v = sp.positions, sp.velocities
        d = p[0] - p[1]
        dist = float(np.linalg.norm(d))
        assert dist >= 1.0 - 1e-9, "重叠应被位置修正消除（不再穿透）"
        norm = d / dist
        rel = float(np.dot(v[0] - v[1], norm))
        assert rel >= -1e-9, "处理后不应仍在接近（旧版相向无冲量 → 持续穿透）"
        assert np.allclose(v.sum(axis=0), 0.0, atol=1e-12), "冲量应守恒总动量"

    def test_separating_receives_no_impulse(self):
        """分离中实体不受冲量（旧版判据写反 → 分离中被反向吸引）。"""
        sp = _spatial([[0.0, 0.0, 0.0], [0.8, 0.0, 0.0]],
                      velocities=[[-2.0, 0.0, 0.0], [2.0, 0.0, 0.0]],
                      masses=[1.0, 1.0], radii=[0.5, 0.5])
        v_before = sp.velocities.copy()
        ctx = ModuleContext(dt=1.0, spatial=sp, arrays={"x": np.zeros(2)})
        phys = PhysicsModule()
        phys.configure({"subsystems": ["collision"], "collision_elasticity": 0.5})
        phys.execute(ctx)
        assert np.allclose(sp.velocities, v_before, atol=1e-12), \
            "已分离实体不应再受速度冲量（位置修正是独立的去重叠步骤）"


# ── 2. P1 静态爆炸源单次施加 ─────────────────────────────────────────────────

def _explosion_pack(**phys_extra):
    phys = {"subsystems": ["explosion"],
            "explosion_sources": [{"center": [0, 0, 0], "power": 200.0, "radius": 100.0}]}
    phys.update(phys_extra)
    return {
        "domain": "test",
        "metrics": [],
        "modules": {
            "pipeline": {"order": ["physics_engine"]},
            "physics_engine": phys,
        },
    }


class TestExplosionSingleApplication:
    def test_static_source_applied_once(self):
        """静态源只经 _params 一条路径施加（旧版 build_context 重复注入 → 2× 力）。"""
        from strategy_forge.algorithms.module_utils import build_context, build_pipeline
        re = _FakeRE(_explosion_pack())
        engine = build_pipeline(re)
        phys_mod = engine.get("physics_engine")
        assert phys_mod is not None
        eids = ["a", "b"]
        ctx = build_context(_states_for(eids), re, eids, 1, spatial_seed=7)
        # 静态源不再注入 trigger_explosion（该键留给动态触发源）
        assert not ctx.metadata.get("trigger_explosion")
        # 手工单次施加期望值（与 _apply_explosions 公式一致）
        p = ctx.spatial.positions
        dists = np.linalg.norm(p, axis=1)
        mask = dists < 100.0
        expected = np.zeros_like(p)
        frac = 1.0 - dists[mask] / (100.0 + 1e-6)
        directions = p[mask] / (dists[mask, np.newaxis] + 1e-6)
        expected[mask] = directions * (200.0 * frac[:, np.newaxis])
        phys_mod.execute(ctx)
        assert np.allclose(ctx.spatial.forces, expected, atol=1e-9), \
            "静态爆炸源应恰好施加一次（旧版双重施加为 2×）"

    def test_dynamic_trigger_still_consumed(self):
        """trigger_explosion（动态源）仍被正常消费并 pop。"""
        sp = _spatial([[10.0, 0.0, 0.0]], masses=[1.0], radii=[0.5])
        ctx = ModuleContext(dt=1.0, spatial=sp)
        ctx.metadata["trigger_explosion"] = [
            {"center": [0, 0, 0], "power": 200.0, "radius": 100.0}]
        phys = PhysicsModule()
        phys.configure({"subsystems": ["explosion"]})
        phys.execute(ctx)
        assert sp.forces[0, 0] > 0, "动态源应产生远离爆心的推力"
        assert "trigger_explosion" not in ctx.metadata, "消费后应 pop"


# ── 3. P1 box_size 读取 + 虚拟距离阈值可达性告警 ─────────────────────────────

class TestBoxSizeFromPack:
    def test_default_box_100(self):
        from strategy_forge.algorithms.module_utils import build_context
        re = _FakeRE({"domain": "t", "metrics": [], "modules": {}})
        eids = ["a", "b", "c"]
        ctx = build_context(_states_for(eids), re, eids, 1, spatial_seed=3)
        assert np.max(np.abs(ctx.spatial.positions)) <= 50.0 + 1e-9

    def test_pack_box_size_applied(self):
        """modules.physics_engine.box_size 流入初始散布（同种子下位置按盒尺度线性缩放）。"""
        from strategy_forge.algorithms.module_utils import build_context
        eids = ["a", "b", "c"]
        ctx_small = build_context(_states_for(eids), _FakeRE({"domain": "t", "metrics": [], "modules": {}}),
                                  eids, 1, spatial_seed=3)
        re_big = _FakeRE({"domain": "t", "metrics": [],
                          "modules": {"physics_engine": {"box_size": 400.0}}})
        ctx_big = build_context(_states_for(eids), re_big, eids, 1, spatial_seed=3)
        assert np.max(np.abs(ctx_big.spatial.positions)) <= 200.0 + 1e-9
        # uniform(-b/2, b/2) = b*(r-0.5) → 同种子下大盒位置 = 小盒 × 4
        assert np.allclose(ctx_big.spatial.positions, ctx_small.spatial.positions * 4.0)

    def test_invalid_box_size_falls_back_default(self):
        from strategy_forge.algorithms.module_utils import build_context
        re = _FakeRE({"domain": "t", "metrics": [],
                      "modules": {"physics_engine": {"box_size": "abc"}}})
        eids = ["a", "b"]
        ctx = build_context(_states_for(eids), re, eids, 1, spatial_seed=3)
        assert np.max(np.abs(ctx.spatial.positions)) <= 50.0 + 1e-9


class TestVirtualThresholdWarning:
    def _cfg(self, thr):
        return {"transition_rules": [
            {"from": "observe", "to": "engage",
             "condition": {"distance_to_enemy": ["<", thr]}}]}

    def test_threshold_above_diagonal_warns(self, caplog):
        from strategy_forge.algorithms.module_utils import _warn_fsm_virtual_threshold_reachability
        with caplog.at_level(logging.WARNING):
            _warn_fsm_virtual_threshold_reachability(self._cfg(200), {"domain": "geo_strategy", "modules": {}})
        assert any("恒真" in r.getMessage() for r in caplog.records), \
            "默认盒（对角线≈173.2）下 distance_to_enemy<200 恒真，应告警"

    def test_threshold_below_diagonal_no_warn(self, caplog):
        from strategy_forge.algorithms.module_utils import _warn_fsm_virtual_threshold_reachability
        with caplog.at_level(logging.WARNING):
            _warn_fsm_virtual_threshold_reachability(self._cfg(100), {"domain": "t", "modules": {}})
        assert not any("恒真" in r.getMessage() for r in caplog.records)

    def test_large_box_allows_large_threshold(self, caplog):
        from strategy_forge.algorithms.module_utils import _warn_fsm_virtual_threshold_reachability
        pack = {"domain": "t", "modules": {"physics_engine": {"box_size": 400.0}}}
        with caplog.at_level(logging.WARNING):
            _warn_fsm_virtual_threshold_reachability(self._cfg(200), pack)
        assert not any("恒真" in r.getMessage() for r in caplog.records)

    def test_build_pipeline_wires_reachability_warning(self, caplog):
        from strategy_forge.algorithms.module_utils import build_pipeline
        pack = {"domain": "geo_like", "metrics": ["strength"],
                "modules": {"pipeline": {"order": ["finite_state_machine"]},
                            "finite_state_machine": {
                                "default_state": "observe",
                                "transition_rules": self._cfg(200)["transition_rules"]}}}
        with caplog.at_level(logging.WARNING):
            build_pipeline(_FakeRE(pack))
        assert any("恒真" in r.getMessage() for r in caplog.records)


# ── 4. P1 metric_ownership 过滤 opinion 双重演化 ─────────────────────────────

class TestMetricOwnershipFilter:
    def _pack(self, ownership):
        return {
            "domain": "info_war_like",
            "metrics": ["public_trust", "narrative_dominance"],
            "modules": {
                "metric_ownership": ownership,
                "pipeline": {"order": ["opinion_dynamics", "ode_engine"]},
                "opinion_dynamics": {"target_metrics": ["public_trust", "narrative_dominance"],
                                     "graph_type": "complete", "epsilon": 0.15},
                "ode_engine": {"equations": {"public_trust": "competitive_logistic"}},
            },
        }

    def test_ode_owned_metric_filtered_from_opinion(self, caplog):
        """info_war 实况：public_trust 归 ode → 不得再被 HK 演化（双重演化）。"""
        from strategy_forge.algorithms.module_utils import build_pipeline
        pack = self._pack({"_doc": "x", "public_trust": "ode", "polarization": "ode"})
        with caplog.at_level(logging.WARNING):
            engine = build_pipeline(_FakeRE(pack))
        op = engine.get("opinion_dynamics")
        assert op._target_metrics == ["narrative_dominance"]
        assert any("双重演化" in r.getMessage() for r in caplog.records)

    def test_non_ode_owner_not_filtered(self):
        from strategy_forge.algorithms.module_utils import build_pipeline
        pack = self._pack({"public_trust": "rule_engine"})
        engine = build_pipeline(_FakeRE(pack))
        assert engine.get("opinion_dynamics")._target_metrics == ["public_trust", "narrative_dominance"]

    def test_real_info_war_pack_filtered(self):
        """真实 rules.json 的 info_war 包：public_trust 应被过滤。"""
        from strategy_forge.algorithms.module_utils import build_pipeline
        repo_rule = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                 "..", "..", "data", "rule", "rules.json")
        if not os.path.exists(repo_rule):
            pytest.skip("rules.json 不可用")
        with open(repo_rule, encoding="utf-8") as f:
            packs = json.load(f)
        iw = packs.get("info_war")
        if not iw:
            pytest.skip("rules.json 无 info_war")
        engine = build_pipeline(_FakeRE(iw))
        op = engine.get("opinion_dynamics")
        assert op is not None and "public_trust" not in op._target_metrics
        assert "narrative_dominance" in op._target_metrics


# ── 5. P2 未知比较符 / 构建期校验 ────────────────────────────────────────────

class TestConditionOperatorSemantics:
    def test_unknown_op_returns_false(self):
        ctx = _flat_ctx(2, arrays={"strength": np.array([50.0, 50.0])})
        assert FiniteStateMachineModule._match_condition(ctx, 0, {"strength": ["lt", 60]}) is False
        assert FiniteStateMachineModule._match_condition(ctx, 0, {"strength": ["!=", 1]}) is False

    def test_empty_and_streak_only_conditions_stay_true(self):
        """空条件/仅 streak 是合法语义（无条件转移 / 停留 N 轮即转移），保持 True。"""
        ctx = _flat_ctx(1)
        assert FiniteStateMachineModule._match_condition(ctx, 0, {}) is True
        assert FiniteStateMachineModule._match_condition(ctx, 0, {"streak": 2}) is True

    def test_validate_rejects_bad_op_and_thr(self):
        from strategy_forge.algorithms.module_utils import (
            ConfigValidationError,
            _validate_fsm_config,
        )
        bad_op = {"transition_rules": [
            {"from": "a", "to": "b", "condition": {"strength": ["lt", 5]}}]}
        with pytest.raises(ConfigValidationError):
            _validate_fsm_config(bad_op, ["strength"])
        bad_thr = {"transition_rules": [
            {"from": "a", "to": "b", "condition": {"strength": [">", "abc"]}}]}
        with pytest.raises(ConfigValidationError):
            _validate_fsm_config(bad_thr, ["strength"])
        bad_shape = {"transition_rules": [
            {"from": "a", "to": "b", "condition": {"strength": 5}}]}
        with pytest.raises(ConfigValidationError):
            _validate_fsm_config(bad_shape, ["strength"])
        ok = {"transition_rules": [
            {"from": "a", "to": "b", "condition": {"strength": [">=", 5], "streak": 2}}],
            "observe_llm_guard": [{"metric": "strength", "op": "<", "threshold": 10}]}
        _validate_fsm_config(ok, ["strength"])  # 合法配置不抛

    def test_validate_rejects_bad_guard_op(self):
        from strategy_forge.algorithms.module_utils import (
            ConfigValidationError,
            _validate_fsm_config,
        )
        cfg = {"transition_rules": [],
               "observe_llm_guard": [{"metric": "strength", "op": "lt", "threshold": 10}]}
        with pytest.raises(ConfigValidationError):
            _validate_fsm_config(cfg, ["strength"])

    def test_shipped_rules_json_passes_validation(self):
        """随包 rules.json 全部域的 transition_rules 均通过新校验（无误伤）。"""
        from strategy_forge.algorithms.module_utils import _validate_fsm_config
        repo_rule = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                 "..", "..", "data", "rule", "rules.json")
        if not os.path.exists(repo_rule):
            pytest.skip("rules.json 不可用")
        with open(repo_rule, encoding="utf-8") as f:
            packs = json.load(f)
        for _dom, pack in packs.items():
            fsm_cfg = (pack.get("modules") or {}).get("finite_state_machine") or {}
            if fsm_cfg.get("transition_rules"):
                _validate_fsm_config(fsm_cfg, pack.get("metrics", []))


# ── 6. P2 _resolve_opponent_metric 负索引防护 ────────────────────────────────

class TestOpponentMetricGuard:
    def _ctx(self):
        sp = _spatial([[0.0, 0.0, 0.0], [5.0, 0.0, 0.0]], radii=[1.0, 1.0])
        return _flat_ctx(2, arrays={"strength": np.array([10.0, 99.0]),
                                    "polarization": np.array([50.0, -50.0])}, spatial=sp)

    def test_negative_enemy_index_ignored(self):
        """enemy_ids=[-1]：旧版负索引回绕误读最后一个实体（strength=99），现返回 None。"""
        ctx = self._ctx()
        ctx.metadata["fsm.enemy_ids"] = [-1]
        assert FiniteStateMachineModule._resolve_opponent_metric(ctx, 0, "strength") is None

    def test_valid_enemy_still_resolved(self):
        ctx = self._ctx()
        ctx.metadata["fsm.enemy_ids"] = [1]
        assert FiniteStateMachineModule._resolve_opponent_metric(ctx, 0, "strength") == pytest.approx(99.0)


# ── 7. P2 polarization 敌我互斥划分 ──────────────────────────────────────────

class TestPolarizationDivision:
    def _polar_ctx(self, polar):
        n = len(polar)
        sp = _spatial([[float(i), 0.0, 0.0] for i in range(n)],
                      radii=[1.0] * n)
        return _flat_ctx(n, arrays={"polarization": np.array(polar, dtype=np.float64)}, spatial=sp)

    @pytest.mark.parametrize("polar", [
        [1.0, -0.5],          # 旧版重叠案例：own=1 与 other=-0.5 同时命中 enemy(异号) 与 ally(|Δ|≤3)
        [1.0, -0.5, 0.5],
        [50.0, 50.0, 50.0],   # 均匀 → 兜底全为敌人
        [-2.0, 3.0, -2.5],
    ])
    def test_division_is_mutually_exclusive(self, polar):
        ctx = self._polar_ctx(polar)
        n = len(polar)
        enemy, ally = FiniteStateMachineModule._auto_divide_by_polarization(ctx, 0, n)
        assert not (set(enemy) & set(ally)), "enemy/ally 不得重叠"
        assert set(enemy) | set(ally) == set(range(1, n)), "ally 应为 enemy 在 others 中的补集"

    def test_overlap_case_now_enemy_only(self):
        ctx = self._polar_ctx([1.0, -0.5])
        assert FiniteStateMachineModule._resolve_metric(ctx, 0, "distance_to_enemy") == pytest.approx(1.0)
        assert FiniteStateMachineModule._resolve_metric(ctx, 0, "distance_to_ally") is None, \
            "旧版该实体会同时被算作 ally（重叠），现互斥后无 ally"

    def test_clean_split_distances(self):
        ctx = self._polar_ctx([1.0, -0.5, 0.5])
        assert FiniteStateMachineModule._resolve_metric(ctx, 0, "distance_to_enemy") == pytest.approx(1.0)
        assert FiniteStateMachineModule._resolve_metric(ctx, 0, "distance_to_ally") == pytest.approx(2.0)


# ── 8. P2 FSM 同轮快照转移 ───────────────────────────────────────────────────

class TestFSMSnapshotTransition:
    def _fsm(self, rules):
        m = FiniteStateMachineModule()
        m.configure({"default_state": "idle", "command_states": ["attack"], "transition_rules": rules})
        return m

    def _ctx(self, strength=80.0):
        return _flat_ctx(1, arrays={"strength": np.array([strength])})

    _CHAIN_RULES = [
        {"from": "idle", "to": "alert", "condition": {"strength": [">", 50]}},
        {"from": "alert", "to": "attack", "condition": {"strength": [">", 50]}},
    ]

    def test_no_multi_hop_in_one_round(self):
        """旧版同轮链式 idle→alert→attack；新版每实体每轮至多一跳。"""
        m = self._fsm(self._CHAIN_RULES)
        ctx = self._ctx()
        m.execute(ctx)
        assert ctx.metadata["fsm.agent_states"][0] == "alert"

    def test_no_multi_hop_regardless_of_rule_order(self):
        """链式规则写在前面也不得同轮多跳（旧版依赖书写顺序）。"""
        m = self._fsm(list(reversed(self._CHAIN_RULES)))
        ctx = self._ctx()
        m.execute(ctx)
        assert ctx.metadata["fsm.agent_states"][0] == "alert"

    def test_second_round_completes_chain(self):
        m = self._fsm(self._CHAIN_RULES)
        ctx = self._ctx()
        m.execute(ctx)
        blob = ctx.metadata["fsm.state_blob"]
        ctx2 = self._ctx()
        ctx2.metadata["fsm.state_blob"] = blob
        m.execute(ctx2)
        assert ctx2.metadata["fsm.agent_states"][0] == "attack"

    def test_first_declared_rule_wins_same_state(self):
        m = self._fsm([
            {"from": "idle", "to": "alert", "condition": {"strength": [">", 50]}},
            {"from": "idle", "to": "panic", "condition": {"strength": [">", 50]}},
        ])
        ctx = self._ctx()
        m.execute(ctx)
        assert ctx.metadata["fsm.agent_states"][0] == "alert"


# ── 9. P2 optimizer 两遍匹配（空名陷阱） ─────────────────────────────────────

class TestOptimizerQuantifiedJudge:
    def _re(self, weights=None):
        pack = {"elimination": ({"weights": weights} if weights else {}), "win_targets": {}}
        return SimpleNamespace(pack=pack, _metrics=["strength"], is_alive=lambda st: True)

    def test_empty_name_state_does_not_steal_match(self):
        """states 含空名实体时，ref='美国' 不得被空名抢走（旧版 `\"\" in ref` 恒真）。"""
        from strategy_forge.engine.optimizer import StrategyOptimizer
        opt = StrategyOptimizer(engine=None)
        re = self._re()
        st_blank = SimpleNamespace(name="", metrics={"strength": 50.0})
        st_us = SimpleNamespace(name="美国", metrics={"strength": 80.0})
        states = {"e0": st_blank, "e1": st_us}
        seen = {}

        def judge(st, wt):
            seen["state"] = st
            return {"success": True, "win_score": 0.9, "cost": 0.1}

        re.judge = judge
        sc = {"win_target": {"entity_ref": "美国", "metrics": {"strength": [">", 70]}}}
        out = opt._judge_quantified(re, states, sc)
        assert seen["state"] is st_us
        assert out.win_score == 0.9
        assert out.rationale.startswith("美国")

    def test_fuzzy_still_works_without_empty_name(self):
        from strategy_forge.engine.optimizer import _own_entity_id
        agents = [SimpleNamespace(name="", entity_id="e0"),
                  SimpleNamespace(name="美国联邦", entity_id="e1")]
        sc = {"win_target": {"entity_ref": "美国"}}
        assert _own_entity_id(agents, sc) == "e1", "模糊匹配应跳过空名候选"

    def test_exact_still_beats_earlier_fuzzy(self):
        from strategy_forge.engine.optimizer import _own_entity_id
        agents = [SimpleNamespace(name="美国驻联合国代表", entity_id="e1"),
                  SimpleNamespace(name="美国", entity_id="e2")]
        sc = {"win_target": {"entity_ref": "美国"}}
        assert _own_entity_id(agents, sc) == "e2"


# ── 10. P2 optimizer 同名场景 ────────────────────────────────────────────────

class TestOptimizerSameNameScenarios:
    def _results(self):
        from strategy_forge.engine.optimizer import RunResult, SimulationOutcome
        return [
            RunResult(scenario="方案A", iteration=0, seed=1, temperature=0.5,
                      outcome=SimulationOutcome(True, 0.9, 0.2, "r1"), action_count=1,
                      scenario_index=0),
            RunResult(scenario="方案A", iteration=0, seed=2, temperature=0.6,
                      outcome=SimulationOutcome(False, 0.3, 0.8, "r2"), action_count=1,
                      scenario_index=1),
        ]

    def test_same_name_scenarios_not_merged(self):
        """旧版按名分组 → 同名方案统计合并、directive last-wins；现按索引独立。"""
        from strategy_forge.engine.optimizer import StrategyOptimizer
        opt = StrategyOptimizer(engine=None)
        scenarios = [{"name": "方案A", "directive": "d0"},
                     {"name": "方案A", "directive": "d1"}]
        report = opt._analyze(self._results(), scenarios, "balanced", "cond")
        assert len(report["scenarios"]) == 2
        assert sorted(s["directive"] for s in report["scenarios"]) == ["d0", "d1"]
        assert report["recommended"]["index"] in (0, 1)

    def test_legacy_results_without_index_group_by_name(self):
        from strategy_forge.engine.optimizer import RunResult, SimulationOutcome, StrategyOptimizer
        r = RunResult(scenario="旧方案", iteration=0, seed=1, temperature=0.5,
                      outcome=SimulationOutcome(True, 0.5, 0.5, "r"), action_count=0)
        assert r.scenario_index == -1
        opt = StrategyOptimizer(engine=None)
        report = opt._analyze([r, r], [{"name": "旧方案", "directive": "d"}], "balanced", "c")
        assert len(report["scenarios"]) == 1
        assert report["scenarios"][0]["index"] == -1
        assert report["scenarios"][0]["directive"] == "d"

    def test_seed_key_includes_directive_hash(self):
        """种子公式（与 one_run 一致）：同名不同 directive → 不同种子；同输入可复现。"""
        base = 12345

        def seed_of(name, directive, i):
            dhash = zlib.crc32(directive.encode("utf-8"))
            return zlib.crc32(f"{base}:{name}:{dhash}:{i}".encode()) % (2 ** 31)

        assert seed_of("A", "d0", 0) != seed_of("A", "d1", 0)
        assert seed_of("A", "d0", 0) == seed_of("A", "d0", 0)
        assert seed_of("A", "d0", 0) != seed_of("A", "d0", 1)


# ── 11. P2 optimizer 权重归一化 ──────────────────────────────────────────────

class TestOptimizerWeightNormalization:
    def test_weight_sum_below_one_normalized(self):
        """权重和 0.4 < 1：旧版 max(1, 0.4) 把分母抬到 1 → 健康度 20%（低估）。"""
        from strategy_forge.engine.optimizer import StrategyOptimizer
        opt = StrategyOptimizer(engine=None)
        re = SimpleNamespace(pack={"elimination": {"weights": {"strength": 0.4}}},
                             _metrics=["strength"], is_alive=lambda st: True)
        states = {"e0": SimpleNamespace(name="A", metrics={"strength": 50.0})}
        out = opt._judge_quantified(re, states, {})
        assert out.cost == pytest.approx(0.5), "50/50 健康度 → cost 应为 0.5（旧版 0.8）"
        assert out.win_score == pytest.approx(1.0)


# ── 12/13. P2 ODE _dt 注入 + 非负钳制 ────────────────────────────────────────

class TestODEDtAndClamp:
    def test_pollution_clamped_at_zero(self):
        from strategy_forge.algorithms.ode_module import _pollution_spread
        dy = _pollution_spread(np.array([0.0]),
                               {"factory_output": np.zeros(1),
                                "green_coverage": np.ones(1), "_dt": 0.125})
        # 旧版：0.001*0 - 0.05*1 - 0 = -0.05 → 穿负；新版钳制到 0
        assert np.allclose(dy, 0.0)

    def test_resource_depletion_clamped(self):
        from strategy_forge.algorithms.ode_module import _resource_depletion
        dy = _resource_depletion(np.array([0.0001]),
                                 {"population": np.ones(1), "_dt": 0.125})
        # 旧版：-0.005（一步穿负）；新版：-values/dt = -0.0008
        assert np.allclose(dy, -0.0008)

    def test_euler_uses_real_sub_dt(self, monkeypatch):
        """Euler 路径注入 _dt=sub_dt（旧版死键恒 1.0）。

        supply=0.02, sub_steps=8 → sub_dt=0.125：钳制幅度 -0.02/0.125=-0.16，
        一个子步恰好归零并被钉在 0。metadata 中的陈旧 _dt=999 应被实际步长覆盖
        （旧版用 999 → 钳制幅度 -2e-5，8 步几乎不动 ≈0.01998）。"""
        import strategy_forge.algorithms.ode_module as ode_mod
        monkeypatch.setattr(ode_mod, "_HAS_SCIPY", False)
        m = ode_mod.ODEModule()
        m.configure({"sub_steps": 8, "equations": {"supply": "supply_consumption"}})
        ctx = ModuleContext(dt=1.0, arrays={"supply": np.array([0.02])})
        ctx.metadata["ode_params"] = {"_dt": 999.0}
        m.execute(ctx)
        assert ctx.arrays["supply"][0] == pytest.approx(0.0, abs=1e-12)

    def test_scipy_uses_ctx_dt(self):
        """scipy 路径注入 _dt=ctx.dt（陈旧 _dt=999 应被覆盖 → 明显衰减）。"""
        import strategy_forge.algorithms.ode_module as ode_mod
        if not ode_mod._HAS_SCIPY:
            pytest.skip("scipy 不可用")
        m = ode_mod.ODEModule()
        m.configure({"equations": {"supply": "supply_consumption"}})
        ctx = ModuleContext(dt=1.0, arrays={"supply": np.array([0.02])})
        ctx.metadata["ode_params"] = {"_dt": 999.0}
        m.execute(ctx)
        # _dt=1 → 钳制 -0.02 → y(1)≈0.02·e^-0.02≈0.0196；旧版 _dt=999 → ≈0.01998
        assert ctx.arrays["supply"][0] < 0.0199


# ── 14. P2 opinion weighted 校验 ─────────────────────────────────────────────

class TestOpinionWeightedValidation:
    def _ctx4(self):
        n = 4
        sp = _spatial(np.random.default_rng(0).uniform(0, 10, (n, 3)).tolist(),
                      radii=[5.0] * n)
        return _flat_ctx(n, arrays={"strength": np.linspace(30, 90, n)}, spatial=sp)

    def _mod(self, **over):
        m = OpinionDynamicsModule()
        cfg = {"target_metrics": ["strength"], "weighted": True,
               "graph_type": "spatial", "epsilon": 0.5}
        cfg.update(over)
        m.configure(cfg)
        return m

    def test_weighted_without_weights_warns_and_falls_back(self, caplog):
        m = self._mod()
        ctx = self._ctx4()
        with caplog.at_level(logging.WARNING):
            m.execute(ctx)
        assert any("relation_weights" in r.getMessage() for r in caplog.records)
        assert ctx.metadata["opinion_dynamics.updated_metrics"] == ["strength"]

    def test_weighted_wrong_shape_warns(self, caplog):
        m = self._mod()
        ctx = self._ctx4()
        ctx.metadata["relation_weights"] = np.ones((3, 3))
        with caplog.at_level(logging.WARNING):
            m.execute(ctx)
        assert any("relation_weights" in r.getMessage() for r in caplog.records)
        assert np.all(np.isfinite(ctx.arrays["strength"]))

    def test_weighted_non_numeric_warns(self, caplog):
        m = self._mod()
        ctx = self._ctx4()
        ctx.metadata["relation_weights"] = "not-a-matrix"
        with caplog.at_level(logging.WARNING):
            m.execute(ctx)
        assert any("relation_weights" in r.getMessage() for r in caplog.records)

    def test_valid_weights_no_warning(self, caplog):
        m = self._mod()
        ctx = self._ctx4()
        ctx.metadata["relation_weights"] = np.ones((4, 4))
        with caplog.at_level(logging.WARNING):
            m.execute(ctx)
        assert not any("relation_weights" in r.getMessage() for r in caplog.records)

    def test_unweighted_missing_weights_no_warning(self, caplog):
        m = self._mod(weighted=False)
        ctx = self._ctx4()
        with caplog.at_level(logging.WARNING):
            m.execute(ctx)
        assert not any("relation_weights" in r.getMessage() for r in caplog.records)


# ── 15. P2 forces 跨轮累积 ───────────────────────────────────────────────────

class TestForcesNoAccumulation:
    def test_explosion_forces_not_accumulating_when_dynamics_off(self):
        sp = _spatial([[10.0, 0.0, 0.0]], masses=[1.0], radii=[0.5])
        phys = PhysicsModule()
        phys.configure({"subsystems": ["explosion"],
                        "explosion_sources": [{"center": [0, 0, 0], "power": 200.0,
                                               "radius": 100.0}]})
        ctx = ModuleContext(dt=1.0, spatial=sp)
        phys.execute(ctx)
        f1 = sp.forces.copy()
        phys.execute(ctx)  # 第二轮（spatial 跨轮沿用）
        assert np.allclose(sp.forces, f1), "dynamics 关闭时爆炸力不得跨轮累积"
        # 与 _apply_explosions 公式一致：direction = dvec/(dist+1e-6)，frac = 1 - dist/(radius+1e-6)
        frac = 1.0 - 10.0 / (100.0 + 1e-6)
        direction = 10.0 / (10.0 + 1e-6)
        expected = direction * 200.0 * frac
        assert sp.forces[0, 0] == pytest.approx(expected, rel=1e-9)

    def test_dynamics_still_consumes_carried_forces(self):
        """dynamics 开启：轮前 forces 被本轮 dynamics 消费（冲击波跨轮语义不变）。"""
        sp = _spatial([[0.0, 0.0, 0.0]], masses=[1.0], radii=[0.5])
        sp.forces[0] = [10.0, 0.0, 0.0]
        phys = PhysicsModule()
        phys.configure({"subsystems": ["dynamics"], "gravity": 0.0, "damping": 1.0})
        ctx = ModuleContext(dt=0.4, spatial=sp)
        phys.execute(ctx)
        assert sp.velocities[0, 0] == pytest.approx(4.0)  # v = (0 + 10·0.4)·1
        assert np.allclose(sp.forces, 0.0), "消费后应清零"


# ── 16. P2 pipeline 未知模块名告警 ───────────────────────────────────────────

class TestUnknownPipelineModule:
    def test_unknown_module_warns(self, caplog):
        from strategy_forge.algorithms.module_utils import build_pipeline
        pack = {"domain": "t", "metrics": [],
                "modules": {"pipeline": {"order": ["physics_engine", "ghost_module"]}}}
        with caplog.at_level(logging.WARNING):
            engine = build_pipeline(_FakeRE(pack))
        assert engine.get("ghost_module") is None
        assert engine.get("physics_engine") is not None
        assert any("ghost_module" in r.getMessage() for r in caplog.records)
