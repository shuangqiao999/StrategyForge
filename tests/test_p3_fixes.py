"""P3 回归测试：轻微逻辑缺陷群（审计第五节）。

覆盖：
1. simulator str 种子 int() 崩溃 → 归一化（数字字符串直通 / crc32 兜底 / 确定性）
2. optimizer _own_entity_id 模糊匹配 first-match 错配 → 精确匹配优先
3. 延迟效应：死实体不调度（淘汰锁定）+ 非数值 delay/effects 不中断 +
   末轮冲刷（apply_round 超过 total_rounds 的延迟不再静默丢失）
4. _smart_sample 中段窗口域感知（文学域 1500 头尾不再被硬编码 2000 覆盖）
5. EntityState.flush_delays / resolve_delays 语义
"""
import os
import sys
import zlib
from types import SimpleNamespace

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

os.environ.setdefault("FORGE_PROVIDER", "lmstudio")
os.environ.setdefault("FORGE_EMBED_PROVIDER", "lmstudio")
_REPO_RULE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "rule")
os.environ["FORGE_RULE_DIR"] = os.path.abspath(_REPO_RULE_DIR)

from strategy_forge.engine.entity_registry import _smart_sample
from strategy_forge.engine.models import DeductionAgentProfile, EntityState
from strategy_forge.engine.optimizer import _own_entity_id
from strategy_forge.engine.rule_engine import RuleEngine
from strategy_forge.engine.simulator import SimulationEngine


def _ag(name, eid):
    return SimpleNamespace(name=name, entity_id=eid)


def _agents():
    return [DeductionAgentProfile(entity_id="a1", name="甲方", persona="p")]


def _st(eid):
    return EntityState(id=eid, name=eid.upper(), domain="military",
                      metrics={"strength": 50.0, "morale": 50.0, "supply": 50.0})


_RANGES = {"strength": [0.0, 100.0], "morale": [0.0, 100.0], "supply": [0.0, 100.0]}


# ── 1. 种子归一化 ───────────────────────────────────────────────────────────

def test_str_seed_does_not_crash_and_is_deterministic():
    """旧版 int(seed) 对 str 种子直接崩溃；现 crc32 兜底且跨实例确定。"""
    e1 = SimulationEngine(agents=_agents(), graph=None, seed="session-abc-123")
    e2 = SimulationEngine(agents=_agents(), graph=None, seed="session-abc-123")
    assert isinstance(e1._spatial_seed, int)
    assert e1._spatial_seed == e2._spatial_seed
    assert e1._spatial_seed == zlib.crc32(b"session-abc-123") & 0x7FFFFFFF


def test_numeric_str_seed_and_int_seed():
    e_num = SimulationEngine(agents=_agents(), graph=None, seed="42")
    assert e_num._spatial_seed == 42
    e_int = SimulationEngine(agents=_agents(), graph=None, seed=7)
    assert e_int._spatial_seed == 7
    e_neg = SimulationEngine(agents=_agents(), graph=None, seed=-5)
    assert e_neg._spatial_seed == (-5 & 0x7FFFFFFF)


def test_none_seed_is_random_int():
    e = SimulationEngine(agents=_agents(), graph=None, seed=None)
    assert isinstance(e._spatial_seed, int)
    assert 0 <= e._spatial_seed <= 0x7FFFFFFF


# ── 2. _own_entity_id 精确匹配优先 ─────────────────────────────────────────

def test_own_entity_id_exact_beats_earlier_fuzzy():
    """旧版单遍 first-match：排在前面的模糊命中抢走精确目标。"""
    agents = [_ag("美国驻联合国代表", "e1"), _ag("美国", "e2")]
    sc = {"win_target": {"entity_ref": "美国"}}
    assert _own_entity_id(agents, sc) == "e2"


def test_own_entity_id_fuzzy_fallback_when_no_exact():
    agents = [_ag("美国", "e1"), _ag("法国", "e2")]
    sc = {"win_target": {"entity_ref": "美国联邦"}}
    assert _own_entity_id(agents, sc) == "e1"


def test_own_entity_id_empty_and_miss():
    agents = [_ag("美国", "e1")]
    assert _own_entity_id(agents, {}) == ""
    assert _own_entity_id(agents, {"win_target": {}}) == ""
    assert _own_entity_id(agents, {"win_target": {"entity_ref": "  "}}) == ""
    assert _own_entity_id(agents, {"win_target": {"entity_ref": "法国"}}) == ""
    # 单字 ref 不做模糊匹配（len>=2 门槛）
    assert _own_entity_id(agents, {"win_target": {"entity_ref": "美"}}) == ""


# ── 3. 延迟效应：调度 / 冲刷 ────────────────────────────────────────────────

class _FakeRE:
    """模仿 RuleEngine 延迟调度/冲刷依赖的接口子集。"""

    def __init__(self, pack, alive_ids):
        self.pack = pack
        self._alive = alive_ids

    def is_alive(self, st):
        return st.id in self._alive

    def _iter_subactions(self, dec):
        yield from RuleEngine._iter_subactions(dec)


def test_schedule_delay_skips_dead_entities():
    """淘汰锁定：死实体不再累积 _pending_delays（旧版永不结算且随快照膨胀）。"""
    pack = {"delay_effects": {"sanction": {"delay": 2, "effects": {"supply": -5.0}}}}
    re = _FakeRE(pack, alive_ids={"a1"})  # a2 已死
    states = {"a1": _st("a1"), "a2": _st("a2")}
    decisions = [
        {"actor_id": "a1", "action_type": "sanction", "intensity": 1.0, "target": "a2"},
        {"actor_id": "a2", "action_type": "sanction", "intensity": 1.0, "target": "a1"},
    ]
    SimulationEngine._schedule_delay_effects(None, re, states, decisions, round_number=1)
    assert states["a1"]._pending_delays, "活实体应调度延迟"
    assert states["a1"]._pending_delays[0]["apply_round"] == 3
    assert states["a2"]._pending_delays == [], "死实体不得调度延迟"


def test_schedule_delay_non_numeric_values_do_not_crash():
    """自定义包 delay/effects 非数值（str/null）不得中断整轮结算。"""
    pack = {"delay_effects": {
        "sanction": {"delay": "soon",  # 非法 → 兜底 1
                     "effects": {"supply": -5.0, "morale": None, "strength": "bad"}},
    }}
    re = _FakeRE(pack, alive_ids={"a1"})
    states = {"a1": _st("a1")}
    decisions = [{"actor_id": "a1", "action_type": "sanction", "intensity": 1.0}]
    SimulationEngine._schedule_delay_effects(None, re, states, decisions, round_number=1)
    assert len(states["a1"]._pending_delays) == 1
    item = states["a1"]._pending_delays[0]
    assert item["apply_round"] == 2, "非法 delay 应兜底为 1"
    assert item["effects"] == {"supply": -5.0}, "非数值 effect 应逐项跳过"


def test_schedule_delay_numeric_str_delay():
    """数字字符串 delay（"2"）应正常转换。"""
    pack = {"delay_effects": {"sanction": {"delay": "2", "effects": {"supply": -5.0}}}}
    re = _FakeRE(pack, alive_ids={"a1"})
    states = {"a1": _st("a1")}
    decisions = [{"actor_id": "a1", "action_type": "sanction", "intensity": 1.0}]
    SimulationEngine._schedule_delay_effects(None, re, states, decisions, round_number=1)
    assert states["a1"]._pending_delays[0]["apply_round"] == 3


def test_flush_final_delays_applies_remaining():
    """末轮冲刷：apply_round 超过 total_rounds 的延迟立即结算，不再静默丢失。"""
    re = _FakeRE({"delay_effects": {}}, alive_ids={"a1"})
    states = {"a1": _st("a1")}
    states["a1"].schedule_delays(8, 2, {"supply": -10.0})  # apply_round=10 > 9
    fake_self = SimpleNamespace(total_rounds=9)
    SimulationEngine._flush_final_delays(fake_self, re, states, round_number=9,
                                         ranges=_RANGES)
    assert states["a1"]._pending_delays == []
    assert states["a1"].metrics["supply"] == 40.0


def test_flush_final_delays_dead_entity_discards():
    """冲刷仍受淘汰锁定：死实体的待决延迟丢弃（防止指标复活）。"""
    re = _FakeRE({"delay_effects": {}}, alive_ids={"a1"})  # a2 已死
    states = {"a1": _st("a1"), "a2": _st("a2")}
    states["a2"].schedule_delays(8, 2, {"strength": +20.0})
    fake_self = SimpleNamespace(total_rounds=9)
    SimulationEngine._flush_final_delays(fake_self, re, states, round_number=9,
                                         ranges=_RANGES)
    assert states["a2"]._pending_delays == []
    assert states["a2"].metrics["strength"] == 50.0, "死实体不得被冲刷复活"


def test_flush_final_delays_non_final_round_noop():
    re = _FakeRE({"delay_effects": {}}, alive_ids={"a1"})
    states = {"a1": _st("a1")}
    states["a1"].schedule_delays(8, 5, {"supply": -10.0})  # apply_round=13，尚未到期
    fake_self = SimpleNamespace(total_rounds=9)
    SimulationEngine._flush_final_delays(fake_self, re, states, round_number=5,
                                         ranges=_RANGES)
    assert len(states["a1"]._pending_delays) == 1
    assert states["a1"].metrics["supply"] == 50.0


def test_entity_state_flush_and_resolve_semantics():
    """flush_delays 结算全部并清空；resolve_delays 只结算到期项（语义不变）。"""
    st = _st("a1")
    st.schedule_delays(1, 2, {"supply": -5.0})   # apply_round=3
    st.schedule_delays(2, 5, {"supply": -3.0, "morale": -2.0})  # apply_round=7
    # resolve：第 2 轮无到期
    assert st.resolve_delays(2) == {}
    assert len(st._pending_delays) == 2
    # resolve：第 3 轮第一项到期
    assert st.resolve_delays(3) == {"supply": -5.0}
    assert len(st._pending_delays) == 1
    # flush：剩余全部结算
    assert st.flush_delays() == {"supply": -3.0, "morale": -2.0}
    assert st._pending_delays == []
    assert st.flush_delays() == {}


# ── 4. _smart_sample 中段窗口域感知 ─────────────────────────────────────────

def _src(n_chars=8000):
    return "".join(f"{i:04d}" for i in range(n_chars // 4))


def test_smart_sample_literary_window_uses_1500():
    """文学域头尾 1500：中段窗口必须由 head_size 推导（旧版硬编码 2000 覆盖）。"""
    src = _src(8000)
    out = _smart_sample(src, max_chars=4000, domain="novel")
    assert out.startswith(src[:1500])
    assert out.endswith(src[-1500:])
    # 第一个中段片段从 1500 开始（旧 bug：从 2000 开始，头尾各漏 500 字）
    assert "--- [片段 1] ---\n" + src[1500:1750] in out


def test_smart_sample_geo_window_uses_2000():
    src = _src(8000)
    out = _smart_sample(src, max_chars=5000, domain="")
    assert out.startswith(src[:2000])
    assert out.endswith(src[-2000:])
    assert "--- [片段 1] ---\n" + src[2000:2250] in out


def test_smart_sample_short_source_unchanged():
    assert _smart_sample("短文本", 8000) == "短文本"


def test_smart_sample_tiny_budget():
    """max_chars 小于头尾默认和 → 头尾收缩为 max_chars//4，不崩溃。"""
    src = _src(8000)
    out = _smart_sample(src, max_chars=100)
    assert out.startswith(src[:25])
    assert out.endswith(src[-25:])


def test_schedule_delay_effects_carries_src():
    """延迟调度携带因果归因载荷（源事件回溯依据）。"""
    pack = {"delay_effects": {"sanction": {"delay": 2, "effects": {"supply": -5.0}}}}
    re = _FakeRE(pack, alive_ids={"a1"})
    states = {"a1": _st("a1")}
    decisions = [{"actor_id": "a1", "action_type": "sanction", "intensity": 1.0}]
    SimulationEngine._schedule_delay_effects(None, re, states, decisions, round_number=4)
    item = states["a1"]._pending_delays[0]
    assert item["src"] == {"agent_id": "a1", "action": "sanction", "round": 4}


def test_resolve_delays_records_fired_with_src():
    """到期项入 _last_fired（带 src 者）；无 src 项不入列。"""
    st = _st("a1")
    st.schedule_delays(1, 2, {"supply": -3.0}, src={"agent_id": "a1", "round": 1})
    st.schedule_delays(1, 9, {"supply": -1.0})
    assert st.resolve_delays(2) == {}
    assert st._last_fired == []
    d = st.resolve_delays(3)
    assert d == {"supply": -3.0}
    assert st._last_fired == [{"src": {"agent_id": "a1", "round": 1},
                               "effects": {"supply": -3.0}}]


def test_write_delay_causal_writes_caused_edges():
    """延迟到期归因接线：按 (agent_id, round) 回溯源事件写 CAUSED 边。"""
    from strategy_forge.engine.simulator import SimulationEngine

    written: list = []

    class _FakeGraph:
        def find_event_by_agent_round(self, aid, rnd):
            assert (aid, rnd) == ("a1", 1)
            return "evt-abc"

        def add_caused(self, eid, tid, metric, amount):
            written.append((eid, tid, metric, amount))
            return True

    fake_self = SimpleNamespace(_persist_events=True, graph=_FakeGraph())
    SimulationEngine._write_delay_causal(
        fake_self, "a2",
        [{"src": {"agent_id": "a1", "action": "sanction", "round": 1},
          "effects": {"supply": -3.0, "morale": -1.0}}])
    assert written == [("evt-abc", "a2", "supply", -3.0),
                       ("evt-abc", "a2", "morale", -1.0)]


def test_write_delay_causal_skips_when_event_missing():
    """源事件缺失（resume 裁剪等）不写边、不抛错。"""
    from strategy_forge.engine.simulator import SimulationEngine

    class _FakeGraph:
        def find_event_by_agent_round(self, aid, rnd):
            return None

        def add_caused(self, *a):
            raise AssertionError("source event missing must not write edge")

    fake_self = SimpleNamespace(_persist_events=True, graph=_FakeGraph())
    SimulationEngine._write_delay_causal(
        fake_self, "a2",
        [{"src": {"agent_id": "a1", "round": 1}, "effects": {"supply": -1.0}}])
