"""第二轮审计修复回归测试（strategic_reasoner / narrative_sorter / llm_client / rule_templates）。

全部离线可跑（-m "not llm" 基线内）：不依赖真实 LLM，chat_fn/client 均为桩。
"""
from __future__ import annotations

import asyncio
import json
import logging
from types import SimpleNamespace

import pytest

# ══════════════════════════════════════════════════════════════════════════
# 1. strategic_reasoner：中文关键词提取（不依赖 LLM，直测函数）
# ══════════════════════════════════════════════════════════════════════════

def test_match_keywords_chinese_extraction():
    """旧版 split() 对中文产出单个长串；jieba 分词后应提取出 ≥2 字关键词。"""
    from strategy_forge.engine.strategic_reasoner import _match_keywords

    kws = _match_keywords("必须优先保障粮食安全和能源供应通道")
    assert kws, "中文干预文本应提取出关键词"
    assert all(len(k) >= 2 for k in kws), "关键词须 ≥2 字"
    assert all(k == k.lower() for k in kws), "关键词须小写（匹配时统一小写化）"
    # 语义关键词应在列（jieba 切分 + cut_for_search 子词）
    assert any(k in ("粮食", "粮食安全", "安全", "能源") for k in kws), f"关键词缺失: {kws}"
    # 旧版行为对照：整句 split 后只有一个元素（永远无法命中候选内容）
    assert len(["必须优先保障粮食安全和能源供应通道"]) == 1


def test_match_keywords_edge_cases():
    from strategy_forge.engine.strategic_reasoner import _match_keywords

    assert _match_keywords("") == []
    assert _match_keywords("   ") == []
    assert _match_keywords("a b c") == [], "单字母词元应被过滤（<2 字）"
    # 英文关键词保留
    kws = _match_keywords("support the alliance with sanctions")
    assert "alliance" in kws or "sanctions" in kws or "support" in kws


# ══════════════════════════════════════════════════════════════════════════
# 2. strategic_reasoner：干预/目标对齐加分对中文生效
# ══════════════════════════════════════════════════════════════════════════

class _FakePreprocessor:
    def __init__(self, intervention: str):
        self._intervention = intervention

    def retrieve_latest_intervention(self):
        return {"content": self._intervention}


def test_intervention_bonus_chinese_selection():
    """中文干预关键词应把命中干预的候选顶到第一位。

    候选 B（命中干预）在输出中排在 A 之后：旧版启发式两者同分 0，
    稳定排序保持 A 在前 → 干预引导落空。修复后 B 必须胜出。
    """
    from strategy_forge.engine.models import DeductionAgentProfile
    from strategy_forge.engine.strategic_reasoner import StrategicReasoner

    cands = [
        {"action": "compete", "target": "", "content": "继续观望市场动态，暂不采取重大行动",
         "rationale": "稳妥起见，避免树敌", "risk_level": "medium"},
        {"action": "compete", "target": "", "content": "立即启动粮食收储专项，优先保障区域粮食安全供给",
         "rationale": "落实外部指令要求", "risk_level": "medium"},
    ]
    payload = json.dumps(cands, ensure_ascii=False)

    def chat_fn(messages, system, temperature):
        return payload

    r = StrategicReasoner(candidate_count=2,
                          preprocessor=_FakePreprocessor("优先保障粮食安全，稳定粮价"),
                          chat_fn=chat_fn)
    agent = DeductionAgentProfile(entity_id="e1", name="测试体", persona="稳健")
    result = asyncio.run(r.reason(agent, {"recent_events": "无"}, 1))
    selected = result["selected"]
    assert "粮食" in selected.get("content", ""), \
        f"命中干预关键词的候选应被选中，实际: {selected}"


def test_goal_alignment_chinese_selection():
    """目标分词后任一词命中即加分：候选只含目标的分词词元（非前 4 字逐字）也应胜出。"""
    from strategy_forge.engine.models import DeductionAgentProfile
    from strategy_forge.engine.strategic_reasoner import StrategicReasoner

    cands = [
        {"action": "collaborate", "target": "", "content": "按既定程序推进日常事务",
         "rationale": "维持现状", "risk_level": "medium"},
        {"action": "collaborate", "target": "", "content": "布局东南亚渠道，扩大海外市场份额",
         "rationale": "拓展增量", "risk_level": "medium"},
    ]
    payload = json.dumps(cands, ensure_ascii=False)

    def chat_fn(messages, system, temperature):
        return payload

    r = StrategicReasoner(candidate_count=2, chat_fn=chat_fn)
    agent = DeductionAgentProfile(entity_id="e1", name="测试体", persona="进取",
                                  goals=["扩大海外市场份额"])
    result = asyncio.run(r.reason(agent, {"recent_events": "无"}, 1))
    assert "海外" in result["selected"].get("content", "") or "市场" in result["selected"].get("content", ""), \
        f"目标对齐候选应被选中，实际: {result['selected']}"


def test_reason_prompt_has_no_english_fallbacks():
    """全中文 prompt 不得夹带英文固定回退串（诱导候选输出英文）。"""
    from strategy_forge.engine.models import DeductionAgentProfile
    from strategy_forge.engine.strategic_reasoner import StrategicReasoner

    captured: dict = {}

    def chat_fn(messages, system, temperature):
        msg = messages[0]
        captured["prompt"] = msg.content if hasattr(msg, "content") else msg["content"]
        return json.dumps([{"action": "observe", "target": "", "content": "观察",
                            "rationale": "r", "risk_level": "low"}], ensure_ascii=False)

    # 无干预、无目标、无信任记录 → 全部走英文回退串路径（旧版）
    r = StrategicReasoner(candidate_count=1, chat_fn=chat_fn)
    agent = DeductionAgentProfile(entity_id="e1", name="测试体", persona="稳健")
    asyncio.run(r.reason(agent, {"recent_events": "无"}, 1))
    prompt = captured["prompt"]
    for bad in ("act naturally", "No immutable goals", "No prior trust history",
                "No external directive", "trusts ", "distrusts", "neutral to",
                "score="):
        assert bad not in prompt, f"prompt 夹带英文回退串: {bad!r}"


def test_trust_summary_chinese():
    from strategy_forge.engine.strategic_reasoner import StrategicReasoner

    r = StrategicReasoner()
    s = r._trust_summary_for("e1")
    assert s == "（无既往信任记录）"
    r.seed_trust("e1", allies=["甲方"], opponents=["乙方"])
    s = r._trust_summary_for("e1")
    assert "信任：甲方" in s and "敌视：乙方" in s
    for bad in ("trusts", "distrusts", "neutral", "score="):
        assert bad not in s


# ══════════════════════════════════════════════════════════════════════════
# 3. strategic_reasoner：_parse_candidates 键名漂移容忍
# ══════════════════════════════════════════════════════════════════════════

def test_parse_candidates_dual_key():
    from strategy_forge.engine.strategic_reasoner import _parse_candidates

    # action_type 键（量化 schema 污染）应被接受并补齐 action 键
    c = _parse_candidates('[{"action_type": "attack", "content": "x"}]')
    assert len(c) == 1 and c[0]["action"] == "attack" and c[0]["content"] == "x"
    # action 键照常
    c = _parse_candidates('[{"action": "compete", "content": "y"}]')
    assert len(c) == 1 and c[0]["action"] == "compete"
    # dict 形态双键
    assert _parse_candidates('{"action_type": "observe"}')[0]["action"] == "observe"
    assert _parse_candidates('{"action": "observe"}')[0]["action"] == "observe"
    # 混合：action_type 候选不再被连带丢弃
    c = _parse_candidates('[{"foo": 1}, {"action_type": "respond", "content": "z"}]')
    assert len(c) == 1 and c[0]["action"] == "respond"
    # 全部无动作键 → 空列表
    assert _parse_candidates('[{"foo": 1}, {"bar": 2}]') == []


def test_parse_candidates_all_dropped_logs_warning(caplog):
    """全部候选被弃时必须留痕（原始输出前 200 字），不再零容忍静默。"""
    from strategy_forge.engine import strategic_reasoner as sr

    raw = json.dumps([{"foo": 1}, {"bar": 2}], ensure_ascii=False)
    with caplog.at_level(logging.WARNING):
        out = sr._parse_candidates(raw)
    assert out == []
    msgs = [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING]
    assert any("action_type" in m for m in msgs), f"缺少键名漂移告警: {msgs}"


# ══════════════════════════════════════════════════════════════════════════
# 3b. strategic_reasoner：决策 schema 对象包裹形态（Strata 400 事故回归）
# ══════════════════════════════════════════════════════════════════════════

def test_parse_candidates_wrapped_object():
    """{"actions": [...]} 包裹形态（新 schema）与旧版裸数组/单对象均正确解析。"""
    from strategy_forge.engine.strategic_reasoner import _parse_candidates

    wrapped = json.dumps({"actions": [
        {"action": "compete", "content": "x", "risk_level": "low"},
        {"action_type": "respond", "content": "y"},
    ]}, ensure_ascii=False)
    c = _parse_candidates(wrapped)
    assert len(c) == 2 and c[0]["action"] == "compete" and c[1]["action"] == "respond"
    # 旧版裸数组（旧提示词/其他引擎输出）不受影响
    assert len(_parse_candidates('[{"action": "observe"}]')) == 1
    # actions 非列表 → 不抛异常，走旧正则路径（无 action 键 → 空）
    assert _parse_candidates('{"actions": "oops"}') == []


def test_reason_wrapped_payload_selected():
    """chat_fn 返回包裹形态 → reason() 正常解析候选并选中（不触发回退）。"""
    from strategy_forge.engine.models import DeductionAgentProfile
    from strategy_forge.engine.strategic_reasoner import StrategicReasoner

    payload = json.dumps({"actions": [
        {"action": "compete", "target": "", "content": "立即启动粮食收储专项",
         "rationale": "r", "risk_level": "medium"}]}, ensure_ascii=False)

    def chat_fn(messages, system, temperature):
        return payload

    r = StrategicReasoner(candidate_count=1, chat_fn=chat_fn)
    agent = DeductionAgentProfile(entity_id="e1", name="测试体", persona="稳健")
    result = asyncio.run(r.reason(agent, {"recent_events": "无"}, 1))
    assert result["selected"]["action"] == "compete"
    assert "llm_fail" not in result, "正常解析不应携带失败标记"


def test_reason_llm_fail_marker_on_exception():
    """决策调用异常回退 observe 时必须携带 llm_fail 标记（UI 可见性）。

    Strata 400 事故教训：回退动作是正常返回值，reasoner 静默吞异常 →
    全场 observe 20+ 轮而 UI 零痕迹，用户无法察觉决策层整体失效。
    """
    from strategy_forge.core.llm_client import LLMResponseError
    from strategy_forge.engine.models import DeductionAgentProfile
    from strategy_forge.engine.strategic_reasoner import StrategicReasoner

    class _RaisingClient:
        async def chat_json(self, messages, **kwargs):
            raise LLMResponseError("LLM 引擎拒绝请求（HTTP 400）: schema 根非 object")

    r = StrategicReasoner(candidate_count=1)
    agent = DeductionAgentProfile(entity_id="e1", name="测试体", persona="稳健")
    result = asyncio.run(
        r.reason(agent, {"recent_events": "无"}, 1, client=_RaisingClient()))
    assert result["selected"]["action"] == "observe"
    assert "llm_fail" in result and "400" in result["llm_fail"]


# 2027-01 实跑日志：美国 决策调用 "model did not return valid JSON: ...
# char 342"（解析位置远低于预算 2000）→ 旧版直接回退 observe，agent 本轮
# 行动丢失。现对齐 reporter._FORMAT_HINT 模式：追加纠正指令重试一次。

_FORMAT_ERR_MSG = ("LLM 引擎结构化输出失败：model did not return valid JSON: "
                   "Expecting value: line 7 column 20 (char 342)"
                   "（解析错误位置 char 342 远低于输出预算 2000"
                   "——模型输出格式非法而非预算截断，同参重试无意义）")


def test_reason_format_error_retried_once_with_hint():
    """决策 JSON 格式非法 → 追加纠正指令重试一次；重试成功则正常选中（不回退）。"""
    from strategy_forge.core.llm_client import LLMResponseError
    from strategy_forge.engine.models import DeductionAgentProfile
    from strategy_forge.engine.strategic_reasoner import StrategicReasoner

    payload = json.dumps({"actions": [
        {"action": "compete", "target": "", "content": "立即启动粮食收储专项",
         "rationale": "r", "risk_level": "medium"}]}, ensure_ascii=False)

    calls: list = []

    class _FlakyClient:
        async def chat_json(self, messages, **kwargs):
            calls.append(messages)
            if len(calls) == 1:
                raise LLMResponseError(_FORMAT_ERR_MSG)
            return SimpleNamespace(text=payload)

    r = StrategicReasoner(candidate_count=1)
    agent = DeductionAgentProfile(entity_id="e1", name="测试体", persona="稳健")
    result = asyncio.run(r.reason(agent, {"recent_events": "无"}, 1,
                                  client=_FlakyClient()))
    assert result["selected"]["action"] == "compete"
    assert "llm_fail" not in result, "重试成功不应携带失败标记"
    assert len(calls) == 2, "格式错误应恰好重试一次"
    # 纠正指令须追加到最后一条 user 消息
    last = calls[-1][-1]
    assert "严格合法的 JSON" in last.content
    assert "\\n" in last.content, "纠正指令须含转义示例"


def test_reason_format_retry_exhausted_falls_back():
    """格式修复重试仍失败 → 回退 observe 且带 llm_fail（重试仅限一次，不无限循环）。"""
    from strategy_forge.core.llm_client import LLMResponseError
    from strategy_forge.engine.models import DeductionAgentProfile
    from strategy_forge.engine.strategic_reasoner import StrategicReasoner

    calls: list = []

    class _AlwaysBadClient:
        async def chat_json(self, messages, **kwargs):
            calls.append(messages)
            raise LLMResponseError(_FORMAT_ERR_MSG)

    r = StrategicReasoner(candidate_count=1)
    agent = DeductionAgentProfile(entity_id="e1", name="测试体", persona="稳健")
    result = asyncio.run(
        r.reason(agent, {"recent_events": "无"}, 1, client=_AlwaysBadClient()))
    assert result["selected"]["action"] == "observe"
    assert "llm_fail" in result and "valid JSON" in result["llm_fail"]
    assert len(calls) == 2, "重试仅限一次（原始+1 纠正重试），不得无限循环"


def test_reason_conn_error_not_retried():
    """连接类异常不走格式修复重试——原样重抛（simulator 指数退避/失败汇总依赖它）。"""
    from strategy_forge.core.llm_client import LLMConnectionError
    from strategy_forge.engine.models import DeductionAgentProfile
    from strategy_forge.engine.strategic_reasoner import StrategicReasoner

    calls: list = []

    class _ConnFailClient:
        async def chat_json(self, messages, **kwargs):
            calls.append(messages)
            raise LLMConnectionError("connection refused")

    r = StrategicReasoner(candidate_count=1)
    agent = DeductionAgentProfile(entity_id="e1", name="测试体", persona="稳健")
    with pytest.raises(LLMConnectionError):
        asyncio.run(r.reason(agent, {"recent_events": "无"}, 1,
                             client=_ConnFailClient()))
    assert len(calls) == 1, "连接错误不得触发格式纠正重试"


def test_reason_quantified_format_error_retried_once():
    """量化路径（默认主路径）同款机制：格式错误追加纠正指令重试一次。"""
    from strategy_forge.core.llm_client import LLMResponseError
    from strategy_forge.engine.models import DeductionAgentProfile
    from strategy_forge.engine.rule_engine import RuleEngine
    from strategy_forge.engine.strategic_reasoner import StrategicReasoner

    payload = json.dumps({"action_type": "attack", "target": "敌方A",
                          "intensity": 0.7, "rationale": "抓住战机"},
                         ensure_ascii=False)

    calls: list = []

    class _FlakyClient:
        async def chat_json(self, messages, **kwargs):
            calls.append(messages)
            if len(calls) == 1:
                raise LLMResponseError(_FORMAT_ERR_MSG)
            return SimpleNamespace(text=payload)

    r = StrategicReasoner(candidate_count=1)
    state = SimpleNamespace(metrics={"strength": 50.0},
                            to_prompt_context=lambda: "测试体: strength=50.0")
    re_eng = RuleEngine.from_domain("military")
    agent = DeductionAgentProfile(entity_id="e1", name="测试体", persona="稳健")
    result = asyncio.run(r.reason_quantified(
        agent, state, re_eng, round_number=1, client=_FlakyClient()))
    assert "llm_fail" not in result, "重试成功不应携带失败标记"
    assert result["action_type"] != "observe"
    assert len(calls) == 2, "格式错误应恰好重试一次"
    last = calls[-1][-1]
    assert "严格合法的 JSON" in last.content


def test_reason_llm_fail_marker_on_unparseable_content():
    """模型输出非空但提不出合法动作（截断 JSON/散文）→ observe 回退必须带
    llm_fail 标记（P0 静默 observe 修复）。

    旧版 _llm_fail 只在异常时置位：解析失败静默回退 observe 且 UI 零痕迹，
    与「模型主动选择观察」无法区分（Strata 400 事故同构）。
    """
    from strategy_forge.engine.models import DeductionAgentProfile
    from strategy_forge.engine.strategic_reasoner import StrategicReasoner

    def chat_fn(messages, system, temperature):
        # 非空但无合法动作结构（截断的 JSON + 散文）
        return "我认为局势很复杂，我们需要谨慎……{\"actions\": [{\"act"

    r = StrategicReasoner(candidate_count=1, chat_fn=chat_fn)
    agent = DeductionAgentProfile(entity_id="e1", name="测试体", persona="稳健")
    result = asyncio.run(r.reason(agent, {"recent_events": "无"}, 1))
    assert result["selected"]["action"] == "observe"
    assert "llm_fail" in result and "候选解析失败" in result["llm_fail"], \
        f"非空不可解析输出未标记 llm_fail: {result.get('llm_fail')}"


def test_candidate_prompt_matches_object_schema():
    """决策提示词必须与对象包裹 schema 同步。

    Strata 400 事故的另一半：schema 改 object 根后，若提示词仍说「只输出
    JSON 数组」，模型输出与 schema 冲突 → 502 structured_output_failed
    （实测变体 D：the answer is not a JSON object）。
    """
    from strategy_forge.engine.models import DeductionAgentProfile
    from strategy_forge.engine.strategic_reasoner import StrategicReasoner

    captured: dict = {}

    def chat_fn(messages, system, temperature):
        m = messages[0]
        captured["prompt"] = m.content if hasattr(m, "content") else m["content"]
        captured["system"] = system
        return json.dumps({"actions": [{"action": "observe", "content": "o"}]},
                          ensure_ascii=False)

    r = StrategicReasoner(candidate_count=1, chat_fn=chat_fn)
    agent = DeductionAgentProfile(entity_id="e1", name="测试体", persona="稳健")
    asyncio.run(r.reason(agent, {"recent_events": "无"}, 1))
    prompt, system = captured["prompt"], captured["system"]
    assert "actions" in prompt, "提示词缺少 actions 字段说明（与 object schema 不同步）"
    assert "纯 JSON 数组" not in prompt and "只输出 JSON 数组" not in prompt
    assert "JSON 对象" in system


# ══════════════════════════════════════════════════════════════════════════
# 4/5. narrative_sorter：批次失败兜底 + 跨批别名合并
# ══════════════════════════════════════════════════════════════════════════

class _StubResp:
    def __init__(self, text: str):
        self.text = text
        self.content = text


class _FakeSortClient:
    """chat_json 桩：handler(call_no, prompt) → _StubResp 或抛异常。"""

    def __init__(self, handler):
        self.handler = handler
        self.calls = 0

    async def chat_json(self, messages, **kwargs):
        self.calls += 1
        msg = messages[0]
        prompt = msg.content if hasattr(msg, "content") else msg["content"]
        return self.handler(self.calls, prompt)


def _fail_handler(call_no, prompt):
    raise RuntimeError("LLM 服务瞬断")


def test_sort_batch_failure_falls_back_not_empty():
    """批次重试一次仍失败 → 整批按原样保留，不静默丢实体。"""
    from strategy_forge.engine.narrative_sorter import sort_narrative_entities

    names = [f"实体{i}" for i in range(5)]
    client = _FakeSortClient(_fail_handler)
    out = asyncio.run(sort_narrative_entities("源文本概览", names, client))
    assert client.calls == 2, "批次失败应重试一次"
    assert {e["name"] for e in out} == set(names), "失败批次应整批按原样保留"


def test_sort_batch_retry_then_success():
    from strategy_forge.engine.narrative_sorter import sort_narrative_entities

    def handler(call_no, prompt):
        if call_no == 1:
            raise RuntimeError("瞬断")
        return _StubResp(json.dumps(
            {"entities": [{"name": "甲", "aliases": ["甲哥"], "reason": "主角"}]},
            ensure_ascii=False))

    client = _FakeSortClient(handler)
    out = asyncio.run(sort_narrative_entities("源文本", ["甲", "乙"], client))
    assert client.calls == 2
    assert out and out[0]["name"] == "甲" and out[0]["aliases"] == ["甲哥"]


def test_sort_batch_failure_warns_via_log_fn():
    from strategy_forge.engine.narrative_sorter import sort_narrative_entities

    msgs: list[str] = []
    client = _FakeSortClient(_fail_handler)
    out = asyncio.run(sort_narrative_entities(
        "源文本", ["甲", "乙"], client,
        log_fn=lambda phase, msg: msgs.append(msg)))
    assert any("按原样保留" in m for m in msgs), f"log_fn 应收到兜底告警: {msgs}"
    assert len(out) == 2


def test_sort_cross_batch_alias_merge():
    """同一角色分属两批（王建国/王总理）→ 合并为一条，故事里不再重复人物。"""
    from strategy_forge.engine.narrative_sorter import sort_narrative_entities

    # 61 实体 → 两批（60+1）；王建国在批1、王总理在批2
    names = ["王建国"] + [f"甲{i}" for i in range(59)] + ["王总理"]
    assert len(names) == 61

    def handler(call_no, prompt):
        if "王建国" in prompt:
            return _StubResp(json.dumps(
                {"entities": [{"name": "王建国", "aliases": ["王总理"], "reason": "核心"}]},
                ensure_ascii=False))
        return _StubResp(json.dumps(
            {"entities": [{"name": "王总理", "aliases": [], "reason": "次要称呼"}]},
            ensure_ascii=False))

    client = _FakeSortClient(handler)
    out = asyncio.run(sort_narrative_entities("源文本", names, client))
    by_name = {e["name"]: e for e in out}
    assert "王总理" not in by_name, "王总理应并入王建国条目，不得独立成条"
    assert "王建国" in by_name
    assert "王总理" in by_name["王建国"]["aliases"]
    assert len(out) == 1, f"两批各 1 条应合并为 1 条，实际 {len(out)} 条"


def test_merge_alias_entries_unit():
    """_merge_alias_entries：name 取先出现者、aliases 并集、parent/role 保留非空者。"""
    from strategy_forge.engine.narrative_sorter import _merge_alias_entries

    entries = [
        {"name": "王建国", "aliases": ["王总理"], "role": "核心",
         "parent": None, "sub_entities": []},
        {"name": "王总理", "aliases": [], "role": "",
         "parent": "北境共和国", "sub_entities": ["秘书处"]},
    ]
    out = _merge_alias_entries(entries)
    assert len(out) == 1
    m = out[0]
    assert m["name"] == "王建国"
    assert "王总理" in m["aliases"]
    assert m["parent"] == "北境共和国", "parent 应保留后者的非空值"
    assert m["role"] == "核心"
    assert m["sub_entities"] == ["秘书处"]

    # 反序：先出现者 name 保留，后者的规范名进入 aliases
    entries2 = [
        {"name": "王总理", "aliases": [], "role": "r1", "parent": None, "sub_entities": []},
        {"name": "王建国", "aliases": ["王总理"], "role": "", "parent": "P", "sub_entities": []},
    ]
    out2 = _merge_alias_entries(entries2)
    assert len(out2) == 1 and out2[0]["name"] == "王总理"
    assert "王建国" in out2[0]["aliases"]


def test_sort_output_has_no_include_flag():
    """include 判定已移除：输出条目不再携带 include_in_simulation（死代码）。"""
    from strategy_forge.engine.narrative_sorter import sort_narrative_entities

    def handler(call_no, prompt):
        return _StubResp(json.dumps(
            {"entities": [{"name": "甲", "aliases": [], "reason": "r"}]},
            ensure_ascii=False))

    client = _FakeSortClient(handler)
    out = asyncio.run(sort_narrative_entities("源文本", ["甲"], client))
    assert out and "include_in_simulation" not in out[0]


# ══════════════════════════════════════════════════════════════════════════
# 6. llm_client：响应解析健壮性
# ══════════════════════════════════════════════════════════════════════════

def test_extract_content_normal():
    from strategy_forge.core.llm_client import _extract_content

    data = {"choices": [{"message": {"content": "你好"}}]}
    assert _extract_content(data) == "你好"


def test_extract_content_null_returns_empty_str():
    """推理型模型 content=null → 返回空字符串，保持 -> str 类型契约。"""
    from strategy_forge.core.llm_client import _extract_content

    out = _extract_content({"choices": [{"message": {"content": None}}]})
    assert out == "" and isinstance(out, str)


def test_extract_content_list_blocks():
    from strategy_forge.core.llm_client import _extract_content

    data = {"choices": [{"message": {"content": [{"text": "a"}, {"text": "b"}]}}]}
    assert _extract_content(data) == "ab"


def test_extract_content_missing_choices_raises_with_snippet():
    """网关 200+error 体 → 带响应片段的明确异常，不再裸 KeyError。"""
    from strategy_forge.core.llm_client import LLMResponseError, _extract_content

    data = {"error": {"message": "gateway exploded upstream"}}
    with pytest.raises(LLMResponseError) as ei:
        _extract_content(data)
    assert "gateway exploded" in str(ei.value), "异常应携带响应片段"


def test_extract_content_missing_message_raises():
    from strategy_forge.core.llm_client import LLMResponseError, _extract_content

    with pytest.raises(LLMResponseError):
        _extract_content({"choices": [{}]})
    with pytest.raises(LLMResponseError):
        _extract_content({"choices": []})
    with pytest.raises(LLMResponseError):
        _extract_content("not-a-dict")


class _FakeHttpResponse:
    status_code = 200

    def __init__(self, payload):
        self._payload = payload

    def json(self):
        return self._payload

    def raise_for_status(self):
        pass


def _make_client_with_post(payload):
    from strategy_forge.core.llm_client import DeductionLLMClient

    client = DeductionLLMClient(api_base="http://fake.local", api_key="k", model="m")

    async def fake_post(url, json=None, **kw):
        return _FakeHttpResponse(payload)

    async def fake_aclose():
        pass

    client._http = SimpleNamespace(post=fake_post, aclose=fake_aclose)
    return client


async def test_chat_error_body_raises_llm_response_error():
    from strategy_forge.core.llm_client import LLMResponseError

    client = _make_client_with_post({"error": {"message": "upstream timeout"}})
    try:
        with pytest.raises(LLMResponseError) as ei:
            await client.chat([{"role": "user", "content": "hi"}])
        assert "upstream timeout" in str(ei.value)
    finally:
        await client.close()


async def test_chat_null_content_returns_empty_string():
    client = _make_client_with_post({"choices": [{"message": {"content": None}}]})
    try:
        resp = await client.chat([{"role": "user", "content": "hi"}])
        assert resp.text == "" and isinstance(resp.text, str)
        assert resp.content == ""
    finally:
        await client.close()


async def test_chat_normal_payload_unchanged():
    """正常响应路径不回归：content 透传、DeductionLLMResponse 结构不变。"""
    client = _make_client_with_post(
        {"choices": [{"message": {"content": "结果"}}], "usage": {"total_tokens": 3}})
    try:
        resp = await client.chat([{"role": "user", "content": "hi"}])
        assert resp.text == "结果"
        assert resp.content == "结果"
        assert resp.get("text") == "结果"
    finally:
        await client.close()


# ══════════════════════════════════════════════════════════════════════════
# 7. rule_templates：兜底规则格式统一 + 宽容加载
# ══════════════════════════════════════════════════════════════════════════

def test_fallback_rules_uniform_format():
    """所有兜底域（含 tech/info_war/geo_strategy）必须为统一格式：
    metrics list + initial_metrics dict + actions/thresholds。
    win_targets 最小集为本次统一的三个域的要求（旧五域保持原样，不扩scope）。"""
    from strategy_forge.core.rule_templates import _FALLBACK_RULES

    for dom, pack in _FALLBACK_RULES.items():
        metrics = pack.get("metrics")
        assert isinstance(metrics, list) and metrics, \
            f"{dom}: metrics 应为非空 list（旧异构格式为 dict）"
        assert not any(isinstance(v, dict) and "base" in v for v in metrics), \
            f"{dom}: 仍存在 base/decay 异构指标"
        im = pack.get("initial_metrics")
        assert isinstance(im, dict), f"{dom}: initial_metrics 应为 dict"
        assert set(im) >= set(metrics), f"{dom}: initial_metrics 未覆盖全部 metrics"
        actions = pack.get("actions")
        assert isinstance(actions, list) and actions, f"{dom}: actions 应为非空 list"
        assert isinstance(pack.get("thresholds"), dict), f"{dom}: thresholds 应为 dict"
        if dom in ("tech", "info_war", "geo_strategy"):
            wt = pack.get("win_targets")
            assert isinstance(wt, dict) and isinstance(wt.get("metrics"), dict) and wt["metrics"], \
                f"{dom}: 缺少 win_targets 最小集"


def test_fallback_rule_engine_usable():
    """兜底路径下 RuleEngine 可正常建状态/裁决（旧异构格式指标全空、裁决 None）。"""
    from strategy_forge.core import rule_templates as rt
    from strategy_forge.engine.rule_engine import RuleEngine

    for dom in ("tech", "info_war", "geo_strategy"):
        eng = RuleEngine(rt._FALLBACK_RULES[dom])
        st = eng.init_state("e1", "测试实体")
        vals = [st.get_metric(m) for m in eng.metrics()]
        assert all(v > 0 for v in vals), f"{dom}: 兜底初值全空/为零: {vals}"
        verdict = eng.judge(st, eng.pack.get("win_targets"))
        assert verdict is not None, f"{dom}: 裁决返回 None"


def test_load_json_file_skips_illegal_top_keys(tmp_path):
    """用户自定义包带 "_comment"/"_version" 等非法顶层键 → 跳过并告警，合法域照常加载。"""
    from strategy_forge.core import rule_templates as rt

    pack = {
        "_comment": "用户自定义规则包",
        "_version": "1.2",
        "military": {
            "domain": "military",
            "display_name": "军事战争",
            "metrics": ["strength", "morale"],
            "initial_metrics": {"strength": 100, "morale": 80},
        },
    }
    f = tmp_path / "custom.json"
    f.write_text(json.dumps(pack, ensure_ascii=False), encoding="utf-8")

    rules = rt._load_json_file(f)
    assert rules is not None, "含非法顶层键的文件不应被整体拒绝"
    assert "military" in rules, "合法域应照常加载"
    assert "_comment" not in rules and "_version" not in rules


def test_load_json_file_single_domain_still_works(tmp_path):
    from strategy_forge.core import rule_templates as rt

    pack = {"domain": "my_domain", "display_name": "自定义",
            "metrics": ["a"], "initial_metrics": {"a": 50}}
    f = tmp_path / "single.json"
    f.write_text(json.dumps(pack, ensure_ascii=False), encoding="utf-8")
    rules = rt._load_json_file(f)
    assert rules and "my_domain" in rules


def test_load_json_file_all_illegal_returns_none(tmp_path):
    from strategy_forge.core import rule_templates as rt

    f = tmp_path / "junk.json"
    f.write_text(json.dumps({"_comment": "x", "_version": 1}), encoding="utf-8")
    assert rt._load_json_file(f) is None
