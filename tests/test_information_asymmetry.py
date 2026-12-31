"""信息差架构回归测试：利己实体 + 隐私边界 + 认知化决策输入。

设计原则（用户愿景）：推演模拟人与事物之间的博弈——每个博弈实体利己、
实体间信息不共享（信息差/隐私）、实体根据自己掌握的局势信息反思并指挥
后续行动。本文件守护该原则的代码级保证：

1. resolve_visibility：显式声明优先，关键词兜底（语义级隐私判定）
2. _event_visible_to：私密事件仅参与者可见（精确分词，防子串泄漏）
3. _dispatch_events：知识传播系统不得成为私密事件泄漏通道
4. _render_other_entity_line：他方认知渲染不含真实指标（去全知视角）
5. _build_causal_feedback：目标方增量只给方向不给精确值
6. RuleEngine.public_metrics：公开指标声明机制（默认全私有）
7. reason_quantified：visibility 声明解析传播 + prompt 认知框架
8. _build_recent_contexts/_dispatch_events：知识队列为他人事件唯一来源
   （own_events 原文旁路修复 + 私密事件参与者亲历直给）
"""
import asyncio
import json
import os
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

os.environ.setdefault("FORGE_PROVIDER", "lmstudio")
os.environ.setdefault("FORGE_EMBED_PROVIDER", "lmstudio")
_REPO_RULE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "rule")
os.environ["FORGE_RULE_DIR"] = os.path.abspath(_REPO_RULE_DIR)

from strategy_forge.engine.models import DeductionAgentProfile
from strategy_forge.engine.narrative_actions import resolve_visibility
from strategy_forge.engine.rule_engine import RuleEngine
from strategy_forge.engine.simulator import (
    SimulationEngine,
    _build_causal_feedback,
    _event_visible_to,
    _render_other_entity_line,
)

# ── 1. resolve_visibility：显式声明优先，关键词兜底 ─────────────────────

def test_resolve_visibility_declared_private_over_clean_content():
    """内容无敏感词但 LLM 声明 private（语义级判定）→ 采信声明。"""
    assert resolve_visibility("collaborate", "与对方达成资源互换协议", "private") == "private"


def test_resolve_visibility_declared_public_over_keyword():
    """内容含敏感词但 LLM 显式声明 public → 采信声明（声明是语义判定）。"""
    assert resolve_visibility("collaborate", "双方公开宣布秘密联合声明", "public") == "public"


def test_resolve_visibility_keyword_fallback():
    """未声明 → 关键词兜底判定。"""
    assert resolve_visibility("collaborate", "双方举行秘密会面密谈") == "private"
    assert resolve_visibility("collaborate", "公开举行联合发布会") == "public"


def test_resolve_visibility_invalid_declared_falls_back():
    """非法声明值 → 回退关键词判定，不崩溃。"""
    assert resolve_visibility("x", "秘密会谈", "secret!") == "private"
    assert resolve_visibility("x", "普通行动", "secret!") == "public"
    assert resolve_visibility("x", "普通行动", "") == "public"
    assert resolve_visibility("x", "普通行动", None) == "public"


# ── 2. _event_visible_to：私密事件仅参与者可见 ──────────────────────────

def test_event_visible_public_for_all():
    """公开事件对所有人可见。"""
    e = {"visibility": "public", "agent": "a1", "participants": "甲方|a1|a2"}
    assert _event_visible_to(e, "a3", "丙方")


def test_event_visible_private_actor_and_participants():
    """私密事件：行动者与参与者（按 id 或名称精确匹配）可见。"""
    e = {"visibility": "private", "agent": "a1", "participants": "甲方|a1|a2"}
    assert _event_visible_to(e, "a1")            # 行动者
    assert _event_visible_to(e, "a2")            # 参与者（id）
    assert _event_visible_to(e, "a9", "甲方")    # 参与者（名称）
    assert not _event_visible_to(e, "a3", "丙方")  # 非参与者


def test_event_visible_private_substring_regression():
    """P2-9 同款回归：observer="美国" 不得误中 participant="美国国防部"。"""
    e = {"visibility": "private", "agent": "u1", "participants": "美国国防部|u1"}
    assert not _event_visible_to(e, "u2", "美国")


def test_event_visible_missing_field_treated_public():
    """无 visibility 字段（旧事件/其他写入方）→ 按公开处理，向后兼容。"""
    assert _event_visible_to({"agent": "a1", "content": "x"}, "a9", "丙方")


# ── 3. _dispatch_events：知识传播不得泄漏私密事件 ───────────────────────

def _mk_dispatch_engine():
    agents = [
        DeductionAgentProfile(entity_id="a1", name="甲方", persona="p1"),
        DeductionAgentProfile(entity_id="a2", name="乙方", persona="p2"),
        DeductionAgentProfile(entity_id="a3", name="丙方", persona="p3"),
    ]
    eng = SimulationEngine(agents=agents, graph=None, total_rounds=5,
                           log_fn=lambda p, m: None, seed=42)
    eng._states = {a.entity_id: None for a in agents}
    return eng


def test_dispatch_events_private_only_to_participants():
    """私密事件仅分发给参与者——知识传播系统曾是私密事件的最大泄漏通道
    （旧版无可见性检查，"延迟+失真"照样把事件本身泄漏给全员）。"""
    eng = _mk_dispatch_engine()
    eng._event_history = [
        {"agent": "a1", "agent_name": "甲方", "content": "公开声明", "round": 1,
         "visibility": "public", "participants": "甲方|a1|"},
        {"agent": "a1", "agent_name": "甲方", "content": "秘密会面", "round": 1,
         "visibility": "private", "participants": "甲方|a1|a2"},
    ]
    eng._dispatch_events(1)
    q2 = eng._agent_knowledge.get("a2", [])
    q3 = eng._agent_knowledge.get("a3", [])
    # 参与者乙方：公开+私密都收到
    assert len(q2) == 2
    assert {k["content_raw"] for k in q2} == {"公开声明", "秘密会面"}
    # 非参与者丙方：只收到公开事件
    assert len(q3) == 1
    assert q3[0]["content_raw"] == "公开声明"
    # 行动者自己不经分发队列（走 own_events 路径）
    assert not eng._agent_knowledge.get("a1", [])


def test_dispatch_events_public_all_receive():
    """对照：公开事件分发给所有非行动者（防止过度修复把公开信息也拦掉）。"""
    eng = _mk_dispatch_engine()
    eng._event_history = [
        {"agent": "a1", "agent_name": "甲方", "content": "公开声明", "round": 1,
         "visibility": "public", "participants": "甲方|a1|"},
    ]
    eng._dispatch_events(1)
    assert len(eng._agent_knowledge.get("a2", [])) == 1
    assert len(eng._agent_knowledge.get("a3", [])) == 1


# ── 4. _render_other_entity_line：去全知视角 ────────────────────────────

def test_render_other_entity_line_no_private_metrics():
    """未声明公开指标 → 他方真实指标/内部键一律不渲染（信息差核心）。"""
    line = _render_other_entity_line(
        "乙方", "military",
        {"strength": 87.3, "morale": 42.0, "_intel_exposed": 1.0},
        set(),  # 规则包未声明任何公开指标
        None, "",
    )
    assert "87.3" not in line and "42.0" not in line
    assert "strength" not in line and "morale" not in line
    assert "_intel_exposed" not in line
    assert "乙方(military)" in line


def test_render_other_entity_line_public_metrics_only():
    """规则包声明的公开指标渲染，未声明的仍不渲染。"""
    line = _render_other_entity_line(
        "乙方", "military",
        {"public_approval": 66.0, "strength": 87.3},
        {"public_approval"}, None, "",
    )
    assert "66.0" in line
    assert "87.3" not in line


def test_render_other_entity_line_no_recent_action_render():
    """P修复（旁路修复）：认知行不再渲染近期行动——原文直给=旁路知识队列。

    旧版在此渲染最近公开事件原文，与 own_events 构成双旁路：知识队列
    刻意延迟/失真压制的事件在此被原文直给。行动信息一律经知识队列
    （近期局势通道）送达；本行只保留公开指标/距离/ToM 认知。
    """
    line = _render_other_entity_line(
        "乙方", "military", {}, set(),
        123.0, "该角色善于伪装",
    )
    assert "近期公开行动" not in line
    assert "123m" in line
    assert "该角色善于伪装" in line


# ── 5. _build_causal_feedback：目标增量去精确化 ─────────────────────────

def test_causal_feedback_blurs_target_deltas():
    """行动者对自己的行动效果只能"估计"：目标方增量给方向不给精确值，
    自身增量保留精确反馈（自身状态是自己知道的）。"""
    out = _build_causal_feedback(
        actor_id="a1", actor_name="甲方", action="attack",
        target_id="a2", target_name="乙方",
        my_deltas={"strength": 10.0},
        target_deltas={"strength": -15.0, "morale": -5.0},
        auto_deltas={}, event_history=[], round_number=2,
        name_to_id={"乙方": "a2"},
    )
    assert "估计" in out                      # 认知框架
    assert "-15" not in out and "-5" not in out  # 无目标方精确数值
    assert "+10" in out                       # 自身增量保留精确值


def test_causal_feedback_no_target_keeps_self_only():
    """无目标时仅自身效应（对照，防止过度修复）。"""
    out = _build_causal_feedback(
        actor_id="a1", actor_name="甲方", action="invest",
        target_id="", target_name="",
        my_deltas={"strength": -3.0}, target_deltas={},
        auto_deltas={}, event_history=[], round_number=1, name_to_id={},
    )
    assert "-3" in out


# ── 6. RuleEngine.public_metrics：公开指标声明机制 ──────────────────────

def test_public_metrics_default_empty():
    """未声明 = 全部私有（安全默认，最大信息差）。"""
    re_eng = RuleEngine.from_custom({"metrics": ["strength", "morale"]})
    assert re_eng.public_metrics() == set()


def test_public_metrics_declared_and_ghost_filtered():
    """声明的公开指标生效；幽灵键（不在 metrics 白名单）被过滤。"""
    re_eng = RuleEngine.from_custom({
        "metrics": ["strength", "public_approval"],
        "public_metrics": ["public_approval", "ghost_metric"],
    })
    pm = re_eng.public_metrics()
    assert "public_approval" in pm
    assert "ghost_metric" not in pm
    assert "strength" not in pm


# ── 7. reason_quantified：visibility 解析 + prompt 认知框架 ─────────────

def _fake_state():
    return SimpleNamespace(
        metrics={"strength": 50.0},
        to_prompt_context=lambda: "测试体(military): strength=50.0",
    )


def _mk_reasoner(payload: str, captured: dict, multi: bool = False):
    from strategy_forge.engine.strategic_reasoner import StrategicReasoner

    def chat_fn(messages, system, temperature):
        m = messages[0]
        captured["prompt"] = m.content if hasattr(m, "content") else m["content"]
        return payload

    return StrategicReasoner(candidate_count=1, chat_fn=chat_fn,
                             enable_multi_action=multi)


def test_reason_quantified_parses_declared_visibility():
    """单动作：LLM 声明的 visibility 传播到决策结果（事件记录层消费）。"""
    captured: dict = {}
    r = _mk_reasoner(json.dumps({
        "action_type": "attack", "target": "敌方", "intensity": 0.7,
        "rationale": "试探", "visibility": "private",
    }), captured)
    re_eng = RuleEngine.from_domain("military")
    agent = DeductionAgentProfile(entity_id="e1", name="测试体", persona="稳健")
    result = asyncio.run(r.reason_quantified(agent, _fake_state(), re_eng, round_number=1))
    assert result.get("visibility") == "private"


def test_reason_quantified_no_visibility_key_when_undeclared():
    """未声明 → 结果不带 visibility 键（事件层回退关键词判定）。"""
    captured: dict = {}
    r = _mk_reasoner(json.dumps({
        "action_type": "attack", "target": "敌方", "intensity": 0.7,
        "rationale": "试探",
    }), captured)
    re_eng = RuleEngine.from_domain("military")
    agent = DeductionAgentProfile(entity_id="e1", name="测试体", persona="稳健")
    result = asyncio.run(r.reason_quantified(agent, _fake_state(), re_eng, round_number=1))
    assert "visibility" not in result


def test_reason_quantified_multi_action_propagates_primary_visibility():
    """多动作模式：主导动作的 visibility 传播到统一返回。"""
    captured: dict = {}
    r = _mk_reasoner(json.dumps({
        "budget": 0.5,
        "actions": [{"action_type": "attack", "weight": 1.0, "target": "",
                     "visibility": "private"}],
        "rationale": "试探",
    }), captured, multi=True)
    re_eng = RuleEngine.from_domain("military")
    agent = DeductionAgentProfile(entity_id="e1", name="测试体", persona="稳健")
    result = asyncio.run(r.reason_quantified(agent, _fake_state(), re_eng, round_number=1))
    assert result.get("visibility") == "private"


def test_reason_prompt_has_imperfect_information_framing():
    """决策 prompt 认知框架：信息差声明 + 利己原则 + 旧全知标题移除。"""
    captured: dict = {}
    r = _mk_reasoner(json.dumps({
        "action_type": "attack", "target": "敌方", "intensity": 0.7,
        "rationale": "试探",
    }), captured)
    re_eng = RuleEngine.from_domain("military")
    agent = DeductionAgentProfile(entity_id="e1", name="测试体", persona="稳健")
    asyncio.run(r.reason_quantified(agent, _fake_state(), re_eng,
                                    other_context="敌方(military): 公开立场未知",
                                    round_number=1))
    prompt = captured["prompt"]
    assert "你无法得知他们的真实内部状态" in prompt   # 信息差声明
    assert "你只为自己的利益与目标行动" in prompt      # 利己原则
    assert "你对其他参与方的认知" in prompt            # 认知化标题
    # 旧全知标题必须移除
    assert "其他参与方状态（仅供你参考" not in prompt


# ── 8. _build_recent_contexts/_dispatch_events：传播旁路修复 ────────────

def _mk_propagation_engine(trust_map: dict, agents: list,
                           name_to_id: dict) -> SimulationEngine:
    """裸 SimulationEngine（绕过 __init__）+ 知识传播依赖项。"""
    eng = SimulationEngine.__new__(SimulationEngine)
    eng.agents = agents
    eng._states = {a.entity_id: None for a in agents}
    eng._name_to_id = name_to_id
    eng._intel_bonuses = {}
    eng._agent_knowledge = {}
    eng._event_history = []

    class _Trust:
        def get_trust(self, source: str, target: str) -> float:
            return trust_map.get(source, {}).get(target, 0.0)
    eng.reasoner = _Trust()
    return eng


def test_recent_contexts_trust_gap_observed():
    """核心回归：信任度延迟必须产生可观察的 agent 上下文差异。

    旁路修复回归：旧版 own_events 把所有可见他人事件原文混入上下文，
    知识队列的延迟/失真完全失效（对手最新行动原文直给）。现他人事件
    只走队列：盟友（信任+2→延迟1轮）事件已送达；对手（信任-2→延迟3轮）
    1 轮前的事件仍被压制——agent 看到的是信息差本身。
    """
    agents = [
        DeductionAgentProfile(entity_id="e_me", name="我", persona=""),
        DeductionAgentProfile(entity_id="e_ally", name="友", persona=""),
        DeductionAgentProfile(entity_id="e_enemy", name="敌", persona=""),
    ]
    eng = _mk_propagation_engine(
        {"e_me": {"友": 2.0, "敌": -2.0}}, agents,
        {"我": "e_me", "友": "e_ally", "敌": "e_enemy"})
    eng._event_history = [
        {"round": 1, "agent": "e_ally", "agent_name": "友", "visibility": "public",
         "content": "友举行军事演习", "participants": ""},
        {"round": 2, "agent": "e_enemy", "agent_name": "敌", "visibility": "public",
         "content": "敌部署导弹", "participants": ""},
        {"round": 3, "agent": "e_me", "agent_name": "我", "visibility": "public",
         "content": "我进行防御部署", "participants": ""},
    ]
    eng._dispatch_events(1)
    eng._dispatch_events(2)
    eng._dispatch_events(3)
    ctx = eng._build_recent_contexts(agents, 3)
    mine = ctx["e_me"]
    # 盟友 R1 事件：延迟 1 → R2 送达 → R3 已 ripe，且署名行动者
    assert "友:" in mine, f"队列条目应署名行动者: {mine}"
    assert "军事演习" in mine, f"盟友事件（延迟1轮）应已送达: {mine}"
    # 对手 R2 事件：延迟 3 → R5 才送达 → R3 仍被压制
    # （旧版 own_events 会把这条原文直给——旁路修复的核心断言）
    assert "导弹部署" not in mine and "敌" not in mine, \
        f"对手事件应仍被延迟压制（原文旁路已修复）: {mine}"
    # 自己的行动原文直给并标注（自己）
    assert "防御部署" in mine and "（自己）" in mine, f"自身行动应原文直给: {mine}"


def test_private_event_participant_gets_raw():
    """私密事件：参与者亲历直给（延迟0/无失真），非参与者不分发，行动者不重复入队。"""
    agents = [
        DeductionAgentProfile(entity_id="e_me", name="我", persona=""),
        DeductionAgentProfile(entity_id="e_part", name="盟", persona=""),
        DeductionAgentProfile(entity_id="e_out", name="旁", persona=""),
    ]
    eng = _mk_propagation_engine({}, agents,
                                 {"我": "e_me", "盟": "e_part", "旁": "e_out"})
    content = "我私下接触盟友并交换秘密协议"
    eng._event_history = [
        {"round": 1, "agent": "e_me", "agent_name": "我", "visibility": "private",
         "content": content, "participants": "盟"},
    ]
    eng._dispatch_events(1)
    q = eng._agent_knowledge
    assert "e_me" not in q, "行动者不入队（经 own_events 原文直给，避免重复）"
    assert "e_out" not in q, "非参与者不得获得私密事件"
    entries = q.get("e_part", [])
    assert len(entries) == 1
    assert entries[0]["deliver_round"] == 1, "参与者亲历：延迟应为 0"
    assert entries[0]["content_delivered"] == content, "参与者亲历：不应失真"
    # 交付验证：当轮即 ripe 且原文
    ripe = SimulationEngine._deliver_ripe_knowledge(eng, "e_part", 1)
    assert len(ripe) == 1 and ripe[0]["content_delivered"] == content


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
