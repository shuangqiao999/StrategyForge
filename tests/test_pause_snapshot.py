# -*- coding: utf-8 -*-
"""P2 回归测试：暂停/恢复快照补全（机制态持久化）。

背景（审计）：旧版 get_state 只存"内容态"（事件/情报/人格），漏掉决定
可复现性的"机制态"——_rng 流状态、FSM 跨轮 blob、空间状态、rollout 基线、
行动去重提示；且暂停快照不存 _simulation_rounds（恢复后报告只见后段）；
_resume_from_pause 末尾清除 store 快照 → phase4 重读必为 None →
engine.restore_state 在恢复路径是死代码。

覆盖：
1. get_state 输出完整 JSON 可序列化（快照经 _json.dumps 持久化的硬契约）
2. _rng 流状态往返：恢复后随机序列与暂停前一致
3. FSM 四件套（blob/states_map/actions_map/command_states）往返
4. SpatialState numpy 数组往返（JSON → ndarray 数值一致）
5. rollout 基线 + 行动去重提示往返（reasoner defaultdict 类型保持）
6. _rounds_to_json / _rounds_from_json 往返保留 actions/state_delta
7. 旧版快照（无新增键）恢复兼容——不崩溃、不误清空
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

os.environ.setdefault("FORGE_PROVIDER", "lmstudio")
os.environ.setdefault("FORGE_EMBED_PROVIDER", "lmstudio")
_REPO_RULE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "rule")
os.environ["FORGE_RULE_DIR"] = os.path.abspath(_REPO_RULE_DIR)

from strategy_forge.algorithms.base import SpatialState
from strategy_forge.engine.models import (DeductionAgentProfile, SimulationAction,
                                          SimulationRound)
from strategy_forge.engine.simulator import SimulationEngine


def _mk_engine(seed: int = 42) -> SimulationEngine:
    agents = [
        DeductionAgentProfile(entity_id="a1", name="甲方", persona="p1"),
        DeductionAgentProfile(entity_id="a2", name="乙方", persona="p2"),
    ]
    return SimulationEngine(agents=agents, graph=None, total_rounds=5,
                            log_fn=lambda p, m: None, seed=seed)


def _populate_transient(eng: SimulationEngine) -> None:
    """注入各类机制态，模拟推演若干轮后的现场。"""
    eng._event_history.append({"round": 3, "agent_name": "甲方", "content": "试探性进攻"})
    eng._last_fsm_state_blob = {
        "states": {"a1": "combat", "a2": "idle"},
        "streaks": {"rule_x": {"a1": 2, "a2": 0}},
        "observe_streak": {"a1": 1, "a2": 3},
        "stale_counters": {"a1": 0, "a2": 4},
    }
    eng._last_fsm_states_map = {"a1": "combat", "a2": "idle"}
    eng._last_fsm_actions_map = {"a1": {"action": "attack", "target": "乙方"}}
    eng._last_fsm_command_states = {"combat", "crisis"}
    sp = SpatialState()
    sp.positions = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    sp.velocities = np.array([[0.1, 0.0, 0.0], [0.0, 0.2, 0.0]])
    sp.masses = np.array([1.5, 2.5])
    sp.radii = np.array([0.5, 0.75])
    sp.forces = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]])
    eng._spatial_state = sp
    eng._enable_rollout = True
    eng._baseline_decisions = {"a1": {"action": "attack", "intensity": 0.7}}
    eng.reasoner._recent_actions["a1"] = ["attack 乙方", "observe"]
    eng.reasoner._recent_action_types["a1"] = ["attack", "observe"]
    eng.reasoner._recent_action_types["a2"] = ["diplomatic_engagement"]


def _json_roundtrip(eng: SimulationEngine) -> SimulationEngine:
    """get_state → json.dumps → json.loads → 新引擎 restore_state。"""
    saved = json.loads(json.dumps(eng.get_state(), ensure_ascii=False))
    eng2 = _mk_engine(seed=42)
    eng2.restore_state(saved)
    return eng2


def test_get_state_json_serializable():
    """快照硬契约：必须可经 _json.dumps 持久化（无 numpy/set 等类型泄漏）。"""
    eng = _mk_engine()
    _populate_transient(eng)
    state = eng.get_state()
    s = json.dumps(state, ensure_ascii=False)  # 不得抛 TypeError
    assert isinstance(json.loads(s), dict)


def test_rng_state_roundtrip():
    eng = _mk_engine(seed=42)
    _populate_transient(eng)
    # 预抽若干（模拟已推演若干轮，消耗了 RNG 流）
    for _ in range(3):
        eng._rng.random()
    # 捕获当前流状态 → JSON 往返 → 恢复到新引擎
    eng2 = _json_roundtrip(eng)
    # getstate() 不推进 RNG，故 eng 与 eng2 此刻处于同一流状态 →
    # 后续抽取序列必须逐位一致（"可复现推演"在暂停恢复路径成立）
    from_eng = [eng._rng.random() for _ in range(5)]
    from_restored = [eng2._rng.random() for _ in range(5)]
    assert from_eng == from_restored, \
        "RNG 流状态未恢复，可复现推演在暂停路径不成立"
    # 且与"全新引擎同种子"的序列不同（说明确实恢复的是中途状态，而非重置）
    fresh = _mk_engine(seed=42)
    fresh_seq = [fresh._rng.random() for _ in range(5)]
    assert from_restored != fresh_seq, "恢复退化为重置（未还原中途流状态）"


def test_fsm_quad_roundtrip():
    eng = _mk_engine()
    _populate_transient(eng)
    eng2 = _json_roundtrip(eng)
    assert eng2._last_fsm_state_blob == eng._last_fsm_state_blob
    assert eng2._last_fsm_states_map == eng._last_fsm_states_map
    assert eng2._last_fsm_actions_map == eng._last_fsm_actions_map
    assert eng2._last_fsm_command_states == eng._last_fsm_command_states


def test_spatial_state_roundtrip():
    eng = _mk_engine()
    _populate_transient(eng)
    eng2 = _json_roundtrip(eng)
    sp = eng2._spatial_state
    assert sp is not None, "空间状态未恢复（下轮将重新散布，物理语义突变）"
    assert np.allclose(sp.positions, eng._spatial_state.positions)
    assert np.allclose(sp.velocities, eng._spatial_state.velocities)
    assert np.allclose(sp.masses, eng._spatial_state.masses)
    assert np.allclose(sp.radii, eng._spatial_state.radii)
    assert np.allclose(sp.forces, eng._spatial_state.forces)


def test_rollout_and_dedup_hints_roundtrip():
    eng = _mk_engine()
    _populate_transient(eng)
    eng2 = _json_roundtrip(eng)
    assert eng2._enable_rollout is True
    assert eng2._baseline_decisions == eng._baseline_decisions
    # 去重提示必须恢复且保持 defaultdict 类型（reasoner 侧直接 [] 访问）
    from collections import defaultdict
    assert isinstance(eng2.reasoner._recent_actions, defaultdict)
    assert eng2.reasoner._recent_actions["a1"] == ["attack 乙方", "observe"]
    assert eng2.reasoner._recent_action_types["a1"] == ["attack", "observe"]
    # 未知键访问不得 KeyError（defaultdict 语义）
    assert eng2.reasoner._recent_actions["no_such"] == []


def test_rounds_json_roundtrip():
    from strategy_forge.engine.orchestrator import _rounds_from_json, _rounds_to_json
    rounds = [
        SimulationRound(
            round_number=1,
            actions=[SimulationAction(agent_id="a1", action_type="attack",
                                      target_id="a2", content="进攻",
                                      metadata={"intensity": 0.8},
                                      timestamp="2026-01-01T00:00:00")],
            state_delta={"states": {"a1": {"name": "甲方", "metrics": {"strength": 70.0}}},
                         "narration": "首轮交锋"},
        ),
        SimulationRound(round_number=2, actions=[], state_delta={}),
    ]
    raw = json.loads(json.dumps(_rounds_to_json(rounds), ensure_ascii=False))
    back = _rounds_from_json(raw)
    assert len(back) == 2
    assert back[0].round_number == 1
    assert back[0].actions[0].agent_id == "a1"
    assert back[0].actions[0].action_type == "attack"
    assert back[0].actions[0].metadata["intensity"] == 0.8
    assert back[0].state_delta["narration"] == "首轮交锋"
    assert back[1].round_number == 2 and back[1].actions == []
    # 非法输入静默跳过
    assert _rounds_from_json(None) == []
    assert _rounds_from_json([{"round_number": "x"}, "junk"]) == []


def test_legacy_snapshot_restore_compatible():
    """旧版快照（无新增键）恢复：不崩溃、既有内容态照常恢复、机制态保持新引擎默认。"""
    eng = _mk_engine()
    eng._event_history.append({"round": 1, "agent_name": "甲方", "content": "旧版事件"})
    legacy = {
        "_event_history": [{"round": 1, "agent_name": "甲方", "content": "旧版事件"}],
        "_narrative_env": {"舆论风向": 60.0},
        "_intel_bonuses": {"a1": {"乙方": 2.0}},
    }
    eng2 = _mk_engine()
    eng2.restore_state(legacy)  # 不得抛异常
    assert eng2._event_history == legacy["_event_history"]
    assert eng2._narrative_env["舆论风向"] == 60.0
    assert eng2._intel_bonuses == {"a1": {"乙方": 2.0}}
    # 无 _rng_state → 保持构造期种子流（不报错）
    assert isinstance(eng2._rng.random(), float)
    # 无 _recent_actions → reasoner 去重字典仍可用
    assert eng2.reasoner._recent_actions.get("a1", []) == []
