"""第二轮审计回归测试：主循环（simulator/orchestrator）修复。

覆盖：
1. 快照补全往返：_pending_corrections / _event_category_log /
   _trust_matrix（嵌套 defaultdict 类型保持，新键不 KeyError）/
   _last_metric_alert_round
2. 新增快照字段 JSON 可序列化硬契约
3. 知识队列快照截断与内存上限对齐（500，旧版 200 → 恢复丢 300 条）
4. 声誉更新多目标拆分（"乙方、丙方"）+ target 为名称/ID 双形态解析
5. 环境趋势快照真实轮号（_round 键）+ 下划线内部键不参与 diff +
   旧快照无轮号时回退下标标签
6. _should_reflect 指标告急冷却（每指标独立 3 轮窗口，新危机指标不被
   其他指标冷却挡掉）+ 旧快照 int 格式恢复归一
7. _should_reflect _own_active_events 全历史按 agent 过滤
   （旧版全局最近 10 条窗口 → 多智能体时自身素材被挤出 → 恒不触发）
8. _flush_final_delays force 参数 + flush_pending_delays_final 公开入口
   （编排器收敛/全灭提前终止时实际末轮 < total_rounds 的延迟结算）
9. 取消轮不提交（叙事模式：gather 后取消 → raise，本轮动作零落盘）
"""
import asyncio
import json
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

os.environ.setdefault("FORGE_PROVIDER", "lmstudio")
os.environ.setdefault("FORGE_EMBED_PROVIDER", "lmstudio")
_REPO_RULE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "rule")
os.environ["FORGE_RULE_DIR"] = os.path.abspath(_REPO_RULE_DIR)

from strategy_forge.engine.models import DeductionAgentProfile, SimulationAction
from strategy_forge.engine.orchestrator import _PhaseCancelledError
from strategy_forge.engine.simulator import SimulationEngine


def _mk_engine(seed: int = 42) -> SimulationEngine:
    agents = [
        DeductionAgentProfile(entity_id="a1", name="甲方", persona="p1"),
        DeductionAgentProfile(entity_id="a2", name="乙方", persona="p2"),
    ]
    return SimulationEngine(agents=agents, graph=None, total_rounds=5,
                            log_fn=lambda p, m: None, seed=seed)


# ── 1+2. 机制态快照补全往返 ──────────────────────────────────────────────

def test_mechanism_state_snapshot_roundtrip():
    """三块补漏机制态 + 告急冷却记录：JSON 往返后语义一致。"""
    eng = _mk_engine()
    eng._pending_corrections["a1"] = [
        {"round": 3, "rounds_ago": 2, "raw_rule": "遇到进攻先撤退", "trigger": "指标告急"},
    ]
    eng._event_category_log["a1"] = {"attack": [{"round": 2, "content": "试探进攻"}]}
    eng.reasoner._trust_matrix["a1"]["乙方"] = -2.5
    eng._last_metric_alert_round["a1"] = {"strength": 7}

    saved = json.loads(json.dumps(eng.get_state(), ensure_ascii=False))  # 硬契约
    eng2 = _mk_engine()
    eng2.restore_state(saved)

    assert eng2._pending_corrections == eng._pending_corrections
    assert eng2._event_category_log == eng._event_category_log
    assert eng2._last_metric_alert_round == {"a1": {"strength": 7}}
    # 信任矩阵必须保持嵌套 defaultdict（record_interaction 直接 [] 访问，
    # 纯 dict 恢复会在新 source 键上 KeyError）
    from collections import defaultdict
    assert isinstance(eng2.reasoner._trust_matrix, defaultdict)
    assert eng2.reasoner._trust_matrix["a1"]["乙方"] == -2.5
    assert eng2.reasoner._trust_matrix["a1"]["新目标"] == 0.0   # 不 KeyError
    assert eng2.reasoner._trust_matrix["全新实体"]["某人"] == 0.0  # 不 KeyError


def test_legacy_snapshot_without_new_keys():
    """旧版快照（无补全键）恢复：不崩溃，机制态保持新引擎默认。"""
    eng = _mk_engine()
    legacy = {"_event_history": [{"round": 1, "agent": "a1", "action": "attack"}]}
    eng.restore_state(legacy)  # 不得抛异常
    assert eng._pending_corrections == {}
    assert eng._event_category_log == {}
    assert eng._last_metric_alert_round == {}


# ── 3. 知识队列截断对齐 ──────────────────────────────────────────────────

def test_knowledge_snapshot_truncation_aligned_500():
    """快照截断必须对齐内存上限 500（旧版 200 → 恢复后永久丢最近 300 条）。"""
    eng = _mk_engine()
    eng._agent_knowledge["a1"] = [{"round_occurred": i, "content": f"e{i}"}
                                  for i in range(600)]
    saved = eng.get_state()
    queue = saved["_agent_knowledge"]["a1"]
    assert len(queue) == 500
    assert queue[-1]["content"] == "e599"   # 保留最新
    assert queue[0]["content"] == "e100"    # 而非旧版的 e400


# ── 4. 声誉更新多目标拆分 ────────────────────────────────────────────────

def test_reputation_multi_target_split():
    """LLM 常输出 "A、B" 多目标串；旧版整串当单一 target → 信任更新静默跳过。"""
    eng = _mk_engine()
    name_to_id = {"甲方": "a1", "乙方": "a2", "丙方": "a3"}
    decisions = [
        # 攻击：-2.5×1.0，多目标拆分后各自独立结算
        {"actor_id": "a1", "action_type": "attack", "intensity": 1.0,
         "target": "乙方、丙方"},
        # 外交：target 为实体 ID 形态（旧版 id→name 反查失败的路径）
        {"actor_id": "a1", "action_type": "diplomacy", "intensity": 0.5,
         "target": "a2"},
    ]
    eng._update_reputation_after_round(decisions, name_to_id)
    tm = eng.reasoner._trust_matrix
    # 乙方：-2.5（攻击）+ 0.75（外交）= -1.75
    assert tm["a1"]["乙方"] == pytest.approx(-1.75)
    # 丙方：仅受攻击影响 -2.5
    assert tm["a1"]["丙方"] == pytest.approx(-2.5)
    # 对称更新（目标→行为方，0.6 权重）：乙方 -1.5 + 0.45 = -1.05
    assert tm["a2"]["甲方"] == pytest.approx(-1.05)
    assert tm["a3"]["甲方"] == pytest.approx(-1.5)


def test_reputation_unknown_target_skipped():
    """无法解析的目标（不在名册）静默跳过，不产生脏键。"""
    eng = _mk_engine()
    name_to_id = {"甲方": "a1", "乙方": "a2"}
    eng._update_reputation_after_round(
        [{"actor_id": "a1", "action_type": "attack", "intensity": 1.0,
          "target": "不存在的势力"}], name_to_id)
    assert eng.reasoner._trust_matrix["a1"] == {}


# ── 5. 环境趋势真实轮号 ──────────────────────────────────────────────────

def test_env_snapshot_real_round_numbers():
    """快照存真实轮号；趋势段用 R{pr}→R{cr}（旧版下标编造，截断后错位）。"""
    eng = _mk_engine()
    eng._narrative_env = {"舆论风向": 60.0, "经济活力": 50.0}
    eng._record_env_snapshot("a1", 3)
    eng._narrative_env["舆论风向"] = 70.0  # +10 ≥ 2 → 显著变化
    eng._record_env_snapshot("a1", 7)
    snaps = eng._env_snapshots["a1"]
    assert snaps[0]["_round"] == 3
    assert snaps[1]["_round"] == 7
    trend = eng._build_env_trend("a1")
    assert "R3→R7" in trend        # 真实轮号，而非下标编造的 R1→R2
    assert "舆论风向" in trend
    assert "_round" not in trend   # 内部元数据键不参与指标 diff


def test_env_trend_legacy_snapshot_fallback():
    """旧快照（无 _round 键）回退下标标签，不崩溃。"""
    eng = _mk_engine()
    eng._env_snapshots = {"a1": [{"舆论风向": 60.0}, {"舆论风向": 75.0}]}
    trend = eng._build_env_trend("a1")
    assert "R1→R2" in trend
    assert "舆论风向" in trend


# ── 6. 指标告急反思冷却 ──────────────────────────────────────────────────

class _FakeRE:
    def thresholds(self):
        return {"strength": 20.0}


class _FakeState:
    metrics = {"strength": 10.0}  # 10 ≤ 20×1.3 → 告急


def test_metric_alert_reflection_cooldown():
    """指标持续告急期间旧版每轮触发反思 LLM；现每 agent 至多每 3 轮一次。"""
    eng = _mk_engine()
    eng._last_reflection_round_n["a1"] = 10  # 避免条件3（长期无反思）干扰
    re_, st = _FakeRE(), _FakeState()

    r1 = eng._should_reflect("a1", 11, st, re_)
    assert r1 is not None and r1.startswith("指标告急")
    # 同轮/冷却窗口内（<3 轮）不再触发
    assert eng._should_reflect("a1", 11, st, re_) is None
    assert eng._should_reflect("a1", 13, st, re_) is None
    # 冷却期满（14-11=3 ≥ 3）再次触发
    r4 = eng._should_reflect("a1", 14, st, re_)
    assert r4 is not None and r4.startswith("指标告急")


class _FakeRE2:
    def thresholds(self):
        return {"strength": 20.0, "morale": 30.0}


class _FakeState2:
    # 两个指标均告急：strength 10 ≤ 26，morale 20 ≤ 39
    metrics = {"strength": 10.0, "morale": 20.0}


def test_metric_alert_cooldown_per_metric_not_shared():
    """反思闸门补遗回归：冷却按指标独立，不按 agent 共享。

    旧版每 agent 共享一个冷却时间戳——strength 在第 11 轮触发反思后，
    第 12 轮 morale 新告急会被 strength 的冷却挡掉（新危机等旧危机冷却）。
    现各指标独立计时：morale 的危机立即触发。
    """
    eng = _mk_engine()
    eng._last_reflection_round_n["a1"] = 10  # 避免条件3干扰
    re_, st = _FakeRE2(), _FakeState2()

    # 注意 dict 迭代序：strength 先被检查并触发（写入冷却）
    r1 = eng._should_reflect("a1", 11, st, re_)
    assert r1 is not None and "strength" in r1
    # 下一轮：strength 仍在冷却，但 morale 是新危机 → 立即触发
    r2 = eng._should_reflect("a1", 12, st, re_)
    assert r2 is not None and "morale" in r2
    # 两指标均已记录冷却：同一轮再问不再触发
    assert eng._should_reflect("a1", 12, st, re_) is None


def test_legacy_alert_round_int_normalized_on_restore():
    """旧快照 {agent: int} 恢复归一为 {agent: {}}：不崩溃、下次告急立即可触发。"""
    eng = _mk_engine()
    eng.restore_state({"_last_metric_alert_round": {"a1": 7}})
    assert eng._last_metric_alert_round == {"a1": {}}
    re_, st = _FakeRE(), _FakeState()
    # 归一后无冷却记录 → 首次告急立即触发（-10 缺省）
    r = eng._should_reflect("a1", 3, st, re_)
    assert r is not None and r.startswith("指标告急")


def test_pattern_alert_reflection_cooldown():
    """模式预警（条件6）按类别独立冷却（≥5 轮）——旧版无冷却：类别计数
    一旦 ≥5 每轮都命中（同一模式每轮烧一次反思 token，直到计数被 20 条
    截断挤掉才停）。首次触发仍立即生效（缺省 -10）。"""
    eng = _mk_engine()
    eng._last_reflection_round_n["a1"] = 100  # 避免条件3（长期无反思）干扰
    # 构造一个 ≥5 条的类别（state/rule_engine 传 None 跳过指标告急块）
    eng._event_category_log["a1"] = {
        "背刺": [{"round": i, "content": "x"} for i in range(5)]
    }

    r1 = eng._should_reflect("a1", 101, None, None)
    assert r1 is not None and r1.startswith("模式预警"), f"首次模式预警未触发: {r1}"
    # 同轮/冷却窗口内（<5 轮）不再触发
    assert eng._should_reflect("a1", 101, None, None) is None
    assert eng._should_reflect("a1", 104, None, None) is None
    # 冷却期满（106-101=5 ≥ 5）再次触发
    r4 = eng._should_reflect("a1", 106, None, None)
    assert r4 is not None and r4.startswith("模式预警")


def test_pattern_alert_cooldown_per_category_not_shared():
    """模式预警冷却按类别独立——旧版共享时间戳时，类别 A 触发后类别 B
    的新模式会被挡 5 轮（新危机等旧危机冷却）。"""
    eng = _mk_engine()
    eng._last_reflection_round_n["a1"] = 100
    eng._event_category_log["a1"] = {
        "背刺": [{"round": i, "content": "x"} for i in range(5)],
        "物资挪用": [{"round": i, "content": "y"} for i in range(5)],
    }
    # dict 迭代序：背刺先被检查并触发（写入冷却）
    r1 = eng._should_reflect("a1", 101, None, None)
    assert r1 is not None and "背刺" in r1
    # 下一轮：背刺在冷却，但物资挪用是新模式 → 立即触发
    r2 = eng._should_reflect("a1", 102, None, None)
    assert r2 is not None and "物资挪用" in r2
    # 两类别均已记录冷却：同一轮再问不再触发
    assert eng._should_reflect("a1", 102, None, None) is None


# ── 7. _own_active_events 全历史过滤 ─────────────────────────────────────

def test_own_active_events_full_history():
    """自身素材被其他 agent 事件挤出全局窗口时，长期无反思保护仍须触发。"""
    eng = _mk_engine()
    eng._last_reflection_round_n["a1"] = 0
    # a1 的唯一主动行动埋在 15 条 a2 事件之前（超出旧版全局最近 10 条窗口）
    eng._event_history.append(
        {"agent": "a1", "action": "attack", "content": "x", "round": 1})
    for i in range(15):
        eng._event_history.append(
            {"agent": "a2", "action": "attack", "content": f"y{i}", "round": 1})
    reason = eng._should_reflect("a1", 10)
    assert reason == "长期无反思保护"  # 旧版：恒 False → 对该 agent 永不触发


def test_observe_events_not_counted_as_material():
    """observe 不算主动行动素材（行为语义不变）。"""
    eng = _mk_engine()
    eng._last_reflection_round_n["a1"] = 0
    eng._event_history.append({"agent": "a1", "action": "observe", "content": "x"})
    for i in range(15):
        eng._event_history.append(
            {"agent": "a2", "action": "attack", "content": f"y{i}", "round": 1})
    assert eng._should_reflect("a1", 10) is None


# ── 8. 末轮冲刷 force + 公开入口 ─────────────────────────────────────────

def test_flush_final_delays_force():
    """实际末轮 < total_rounds（收敛/全灭提前终止）时，force 冲刷待决延迟。"""
    from strategy_forge.engine.rule_engine import RuleEngine
    re_eng = RuleEngine.from_domain("military")
    st = re_eng.init_state("e1", "测试")
    st.schedule_delays(current_round=4, delay_rounds=3, effects={"strength": -5.0})
    # apply_round=7 > total_rounds=5 → 正常 resolve_delays 语义下永不结算
    before = dict(st.metrics)
    eng = _mk_engine()  # total_rounds=5

    # 非 force + 实际末轮 4 < 5 → 不冲刷（守卫保持）
    eng._flush_final_delays(re_eng, {"e1": st}, 4, re_eng.ranges())
    assert st._pending_delays, "非 force 且非末轮不应冲刷"

    # force → 立即结算（即使实际末轮 < total_rounds）
    eng._flush_final_delays(re_eng, {"e1": st}, 4, re_eng.ranges(), force=True)
    assert not st._pending_delays
    assert st.metrics["strength"] < before["strength"]


def test_flush_pending_delays_final_public_entry():
    """编排器提前终止调用的公开入口：强制结算 + 死实体延迟丢弃。"""
    from strategy_forge.engine.rule_engine import RuleEngine
    re_eng = RuleEngine.from_domain("military")
    st = re_eng.init_state("e1", "测试")
    st.schedule_delays(current_round=4, delay_rounds=5, effects={"strength": -8.0})
    dead = re_eng.init_state("e2", "死者")
    dead.schedule_delays(current_round=4, delay_rounds=5, effects={"strength": -8.0})
    # 制造死实体：全指标压到极小值（weighted_score/hard_core/thresholds
    # 三种淘汰判定结构下均出局），不依赖具体规则包的淘汰模式
    for m in re_eng.metrics():
        dead.metrics[m] = -1e6
    assert not re_eng.is_alive(dead)
    dead_before = dict(dead.metrics)

    eng = _mk_engine()
    eng._quantified = True
    eng._rule_engine = re_eng
    eng._states = {"e1": st, "e2": dead}
    eng.flush_pending_delays_final(4)

    assert not st._pending_delays and not dead._pending_delays
    assert st.metrics["strength"] < 100.0  # 活实体已结算
    # 死实体延迟被丢弃（淘汰锁定：指标不复活、不结算）
    assert dead.metrics == dead_before


# ── 9. 取消轮不提交（叙事模式）───────────────────────────────────────────

def test_cancelled_round_not_committed_narrative():
    """取消发生在决策 gather 之后：本轮动作整体丢弃，事件历史零写入。"""
    eng = _mk_engine()
    ev = asyncio.Event()
    eng._cancel = ev
    calls = {"n": 0}

    async def _fake_decide(client, agent, rnd):
        calls["n"] += 1
        ev.set()  # 取消信号在首个 agent 决策返回后到达
        return SimulationAction(agent_id=agent.entity_id, action_type="attack",
                                target_id="a2", content="试探",
                                timestamp="2026-01-01T00:00:00")

    eng._agent_decide = _fake_decide
    with pytest.raises(_PhaseCancelledError):
        asyncio.run(eng.run_round(1))

    # 轮未提交：事件历史为空（旧版会把首个 agent 的动作落盘并正常返回该轮）
    assert eng._event_history == []
    # 第二个 agent 在信号量后短路（取消已置位）
    assert calls["n"] == 1


def test_uncancelled_round_commits_normally():
    """对照：无取消时轮正常提交（防止过度修复把正常轮也拦下）。"""
    eng = _mk_engine()
    ev = asyncio.Event()  # 不置位
    eng._cancel = ev
    eng._persist_events = False  # graph=None：跳过 Kuzu/向量库落盘，仅内存历史

    async def _fake_decide(client, agent, rnd):
        return SimulationAction(agent_id=agent.entity_id, action_type="attack",
                                target_id="a2", content="正常动作",
                                timestamp="2026-01-01T00:00:00")

    eng._agent_decide = _fake_decide
    rnd = asyncio.run(eng.run_round(1))
    assert len(rnd.actions) == 2
    assert len(eng._event_history) == 2


def test_env_impact_prompt_examples_are_valid_json():
    """env_impact 提示词的参考示例必须是合法 JSON。

    2026-12 E2E 实测：示例值带前导 +（{"舆论风向": +5}）是非法 JSON 数字 →
    模型照抄示例 → 引擎严格解析报 "Expecting value ... (char 9)"（502），
    全部 env_impact 调用失败，且预算倍增逻辑误判为截断空耗重试。
    AST 扫描 simulator 模块全部字符串常量，提取环境变量示例片段逐一验证。
    """
    import ast
    import inspect
    import re as _re

    import strategy_forge.engine.simulator as sim_mod
    src = inspect.getsource(sim_mod)
    frags = []
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            frags.extend(_re.findall(r'\{"舆论风向"[^}]*\}', node.value))
    assert len(frags) >= 3, (
        f"应扫到至少 3 处环境变量示例（格式示例+2 参考示例），实际 {len(frags)}"
        "（提示词被重构？请同步本护栏）")
    for frag in frags:
        try:
            json.loads(frag)
        except json.JSONDecodeError as e:
            pytest.fail(f"env_impact 提示词示例非法 JSON（{e}）: {frag}")


# ── 10. 用户强制 override 弹出归还（2026-12 深度审查批次③ P2-9） ──────────

def _mk_eng_with_store(store):
    agents = [DeductionAgentProfile(entity_id="a1", name="甲方", persona="p1")]
    return SimulationEngine(agents=agents, graph=None, total_rounds=5,
                            log_fn=lambda p, m: None, seed=42,
                            fsm_override_store=store)


def test_pop_override_carries_store_key_without_polluting_entry():
    """_pop_override 返回 dict 携带 _ov_store_key/_ov_remaining，且不污染
    store 条目（P2 修复）。

    取消轮回退需按原 store 键（可能是 agent 名称而非 entity_id）原样归还；
    旧版返回 dict 不带键只能拿 actor_id 猜（store 键是名称时误放 entity_id
    下），且 remaining 恒重建为 1。修复后键随返回 dict 携带，store 条目
    不再被 _ov_ 键污染。
    """
    store = {"甲方": {"action_type": "compete", "intensity": 0.8,
                      "target": "乙方", "remaining": 1}}
    eng = _mk_eng_with_store(store)
    agent = eng.agents[0]
    popped = eng._pop_override(agent)
    assert popped is not None
    assert popped["action_type"] == "compete"
    # P2：键随返回 dict 携带（取消回退重建依据）
    assert popped["_ov_store_key"] == "甲方"
    assert popped["_ov_remaining"] == 0
    # remaining 耗尽 → store 条目删除
    assert store == {}


def test_pop_override_remaining_decrement_not_polluted():
    """remaining>1 时原地递减并保留条目；返回 dict 携带原键与弹出后剩余。"""
    store = {"a1": {"action_type": "compete", "intensity": 0.6,
                    "target": "", "remaining": 3}}
    eng = _mk_eng_with_store(store)
    popped = eng._pop_override(eng.agents[0])
    assert popped["_ov_store_key"] == "a1"
    assert popped["_ov_remaining"] == 2
    # store 条目原地递减，且不含任何 _ov_ 污染键
    assert store["a1"]["remaining"] == 2
    assert not any(k.startswith("_ov_") for k in store["a1"])


def test_pop_override_matches_by_name_and_id():
    """按名称或 entity_id 均可命中 store 键（routes 传入的是 agent 字符串）。"""
    store_name = {"乙方": {"action_type": "observe", "intensity": 0.5,
                           "target": "", "remaining": 1}}
    store_id = {"a2": {"action_type": "compete", "intensity": 0.5,
                       "target": "", "remaining": 1}}
    agents = [DeductionAgentProfile(entity_id="a1", name="甲方", persona="p1"),
              DeductionAgentProfile(entity_id="a2", name="乙方", persona="p2")]
    eng1 = _mk_eng_with_store(store_name)
    assert eng1._pop_override(agents[1]) is not None  # 名称命中
    eng2 = _mk_eng_with_store(store_id)
    assert eng2._pop_override(agents[1]) is not None  # entity_id 命中
    # 无匹配 → None
    eng3 = _mk_eng_with_store({"不存在": {"action_type": "observe",
                                          "intensity": 0.5, "target": "",
                                          "remaining": 1}})
    assert eng3._pop_override(agents[0]) is None
