"""第二轮审计回归测试：报告生成器（reporter.py）缺陷修复。

覆盖（对应审计条目）：
1. [P1] key_events 结算括号（硬性规则9可执行化）
2. [P1] 因果归因负向指标极性修正
3. [P1] 叙事模式 agent id→name 图谱映射
4. [P1] JSON 解析失败重试：截断保持预算+强化指令，发散才减半
5. [P1] 客观裁决与叙事矛盾的轻量后置校验
6. [P2] causal_summary 确定性生成；deviation_analysis 移除
7. [P2] 转折点事件真名+中文指标
8. [P2] 裁决摘要分列已淘汰/未达标；未知 logic 如实描述
9. [P2] 缺 narrative 键进重试；风险全空条目过滤
10. [P2] 量化摘要 win_targets 指标注入；initial_metrics 首值修正
11. [P2] 量化配置异常降级明示
12. [P2] agent_overview 注册中心+图谱合并
"""
import asyncio
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

os.environ.setdefault("FORGE_PROVIDER", "lmstudio")
os.environ.setdefault("FORGE_EMBED_PROVIDER", "lmstudio")
_REPO_RULE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "rule")
os.environ["FORGE_RULE_DIR"] = os.path.abspath(_REPO_RULE_DIR)


from strategy_forge.engine.models import (
    DeductionSession,
    EntityState,
    SimulationAction,
    SimulationRound,
)
from strategy_forge.engine.reporter import (
    _build_quantified_summary,
    _causal_dir_label,
    _claims_victory,
    _looks_truncated,
    _settlement_suffix,
    compute_objective_verdict,
    generate_report,
)
from strategy_forge.engine.rule_engine import RuleEngine

# ─────────────────────────── 纯函数单元 ───────────────────────────

def test_settlement_suffix_formats_chinese_deltas():
    """条目1：结算括号——中文名+带符号数值；无 deltas 不加括号。"""
    assert _settlement_suffix({"strength": -3.0, "morale": 1.0}) == "（军力 -3.0，士气 +1.0）"
    assert _settlement_suffix({}) == ""
    assert _settlement_suffix(None) == ""
    # 内部标记与零值不进结算括号
    assert _settlement_suffix({"_intel_exposed": 1, "strength": 0.0}) == ""


def test_causal_dir_polarity_negative_metrics():
    """条目2：负向指标（越高越坏）delta>0 → 削弱侧措辞，不得标"助益"。"""
    assert _causal_dir_label(10.0, "strength", set()).startswith("助益")
    assert _causal_dir_label(-10.0, "strength", set()).startswith("削弱")
    assert "削弱" in _causal_dir_label(12.0, "fatigue", {"fatigue"})
    assert "助益" in _causal_dir_label(-5.0, "fatigue", {"fatigue"})
    assert "持平" in _causal_dir_label(0.0, "fatigue", {"fatigue"})
    # 空集合兜底：行为与旧版一致（不崩溃）
    assert _causal_dir_label(5.0, "polarization", None).startswith("助益")


def test_looks_truncated():
    """条目4：截断启发式——括号未闭合/空输出 → True；完整 JSON → False。"""
    assert _looks_truncated('{"narrative": "写到一半被截断') is True
    assert _looks_truncated("") is True
    assert _looks_truncated(None) is True
    assert _looks_truncated('{"narrative": "完整正文", "conclusion": "x"}') is False


def test_claims_victory_with_negation_guard():
    """条目5：胜出断言扫描——否定前缀命中不算断言。"""
    assert _claims_victory("Alpha最终胜出，掌控全局") is True
    assert _claims_victory("Beta达成目标") is True
    assert _claims_victory("各方均未达成目标") is False
    assert _claims_victory("他未能获胜") is False
    assert _claims_victory("局势仍然胶着，各方僵持") is False


def test_verdict_splits_eliminated_and_not_met():
    """条目8：summary 分列"已淘汰方/未达标方"，losers 兼容旧键。"""
    re = RuleEngine.from_domain("military")
    winner = EntityState(id="w", name="胜方", domain="military",
                         metrics={"strength": 80, "morale": 70, "supply": 80})
    not_met = EntityState(id="n", name="未达标者", domain="military",
                          metrics={"strength": 30, "morale": 40, "supply": 20})
    elim = EntityState(id="e", name="已淘汰者", domain="military",
                       metrics={"strength": 5, "morale": 40, "supply": 20})
    v = compute_objective_verdict(re, {"w": winner, "n": not_met, "e": elim})
    assert v is not None
    assert v["winners"] == ["胜方"]
    assert v["eliminated"] == ["已淘汰者"]       # hard_core strength≤8 → 已淘汰
    assert v["not_met"] == ["未达标者"]          # 加权分≥20 仍在局中
    assert set(v["losers"]) == {"未达标者", "已淘汰者"}  # 旧键兼容
    assert "已淘汰方：已淘汰者" in v["summary"]
    assert "未达标方：未达标者" in v["summary"]


def test_verdict_logic_desc_honest():
    """条目8：未知 logic 值如实写"自定义判定逻辑"，不再硬编码"加权得分≥0.5"。"""
    re = RuleEngine.from_domain("military")
    re.pack["win_targets"]["threshold_logic"] = "fuzzy_vote"
    v = compute_objective_verdict(re, {"w": EntityState(
        id="w", name="胜方", domain="military", metrics={"strength": 80})})
    assert "自定义判定逻辑" in v["logic_desc"]
    assert "加权得分≥0.5" not in v["logic_desc"]
    re2 = RuleEngine.from_domain("military")
    re2.pack["win_targets"]["threshold_logic"] = "weighted_score"
    v2 = compute_objective_verdict(re2, {"w": EntityState(
        id="w", name="胜方", domain="military", metrics={"strength": 80})})
    assert v2["logic_desc"] == "加权得分≥0.5"


def test_quantified_summary_includes_win_metrics():
    """条目10：win_targets 指标健康（不逼近淘汰线）也必须注入；上限 8 去重。"""
    metrics = {f"m{i}": 50.0 for i in range(10)}
    metrics["m0"] = 80.0  # 逼近淘汰线（th=70，80 ≤ 91）
    metrics["m9"] = 95.0  # 胜利条件指标，健康
    st = EntityState(id="x", name="实体X", domain="generic", metrics=metrics)
    states = {"x": st}
    thresholds = {"m0": 70.0}
    out = _build_quantified_summary([], states, thresholds, win_metrics={"m9"})
    assert "m9" in out, "win_targets 指标必须出现在量化摘要"
    assert "m7" not in out, "去重+上限8后 m7 应被挤出"
    # 无 win_metrics 时 m9 仍不出现（证明注入来自 win_metrics 而非巧合）
    out_old = _build_quantified_summary([], states, thresholds)
    assert "m9" not in out_old


def test_quantified_summary_initial_metrics_first_value():
    """条目10：首值优先取规则包 initial_metrics（history 截断时首条 old 失真）。"""
    st = EntityState(id="x", name="实体X", domain="military",
                     metrics={"strength": 0.0},
                     history=[{"round": 2, "metric": "strength",
                               "old": 60.0, "delta": -60.0, "new": 0.0}])
    out = _build_quantified_summary([], {"x": st}, {"strength": 15.0},
                                    initial_metrics={"strength": 100.0})
    assert "首100" in out
    # 规则包不可达 → 回退 history 首条 old（现状）
    out2 = _build_quantified_summary([], {"x": st}, {"strength": 15.0})
    assert "首60" in out2


def test_quantified_summary_chinese_labels():
    st = EntityState(id="x", name="实体X", domain="military",
                     metrics={"strength": 80.0, "fatigue": 10.0})
    out = _build_quantified_summary([], {"x": st}, {})
    assert "军力" in out and "疲劳度" in out


# ─────────────────── generate_report 集成（mock LLM/图谱） ───────────────────

class _FakeGraph:
    """最小图谱替身：支持 reporter 用到的 query/get_event_sequence/get_causal_summary。"""

    AGENT_TABLE = "Agent"

    def __init__(self, agent_rows=None, causal=None):
        # agent_rows: [(id, name, persona), ...]
        self.agent_rows = agent_rows or []
        self.causal = causal or []

    def query(self, q, params=None):
        if "a.id, a.name" in q:
            return [(r[0], r[1]) for r in self.agent_rows]
        if "a.name, a.persona" in q:
            return [(r[1], r[2]) for r in self.agent_rows]
        return []

    def get_event_sequence(self, limit=30):
        return []

    def get_causal_summary(self, limit=15):
        return list(self.causal)


class _FakeResp:
    def __init__(self, text):
        self.text = text


def _install_fake_llm(monkeypatch, responses):
    """替换 DeductionLLMClient，按序返回 responses（用尽后重复最后一条）。"""
    import strategy_forge.core.llm_client as llm_mod
    calls: list[dict] = []
    it = iter(responses)
    last_text = responses[-1]

    class _FakeLLMClient:
        def __init__(self, *a, **k):
            pass

        async def chat_json(self, messages, system=None, schema_name=None,
                            temperature=None, max_tokens=None):
            nonlocal last_text
            try:
                text = next(it)
            except StopIteration:
                text = last_text
            calls.append({"messages": messages, "max_tokens": max_tokens})
            return _FakeResp(text)

    monkeypatch.setattr(llm_mod, "DeductionLLMClient", _FakeLLMClient)
    return calls


def _session(agent_count=2):
    return DeductionSession(id="s-test", title="测试推演", agent_count=agent_count,
                            current_round=3, entity_count=2, relation_count=1)


def _rounds_with_deltas():
    return [SimulationRound(round_number=1, actions=[
        SimulationAction(agent_id="agent-alpha-0001", action_type="strike",
                         content="发起军事打击，摧毁敌方补给线",
                         metadata={"deltas": {"strength": -3.0, "morale": 1.0,
                                              "_intel_exposed": 1}}),
    ])]


def _logs():
    out: list[tuple[str, str]] = []
    return out, (lambda p, m: out.append((p, m)))


_GOOD = '{"narrative": "完整正文", "conclusion": "凝练总结", "risk_alerts": [], "recommendations": []}'


def test_narrative_mode_agent_names_and_settlement_parens(monkeypatch):
    """条目1+3：叙事模式（states=None）用图谱 id→name 真名 + 结算括号注入 prompt。"""
    graph = _FakeGraph(agent_rows=[("agent-alpha-0001", "阿尔法", "冷峻")],
                       causal=[{"source": "阿尔法", "target": "贝塔",
                                "metric": "fatigue", "amount": 12.0}])
    calls = _install_fake_llm(monkeypatch, [_GOOD])
    logs, log_fn = _logs()
    rep = asyncio.run(generate_report(
        session=_session(), graph=graph, rounds=_rounds_with_deltas(), log_fn=log_fn))
    prompt = calls[0]["messages"][0].content
    assert "阿尔法" in prompt, "叙事模式必须用图谱真名，不得用 uuid 片段"
    assert "agent-alpha-0001" not in prompt, "完整 agent_id 不得泄漏进 prompt"
    assert "（军力 -3.0，士气 +1.0）" in prompt, "结算括号必须注入（硬性规则9可执行化）"
    # 条目6：causal_summary 确定性生成（两种模式均落盘），deviation_analysis 移除。
    # 注：此处无量化配置，极性不可得 → 兜底空集合（旧口径），极性修正见
    # test_causal_polarity_* 两测。
    assert rep.causal_summary and "疲劳度" in rep.causal_summary[0]
    assert not hasattr(rep, "deviation_analysis"), "deviation_analysis 死链路已整体移除"
    assert rep.summary == "完整正文"


def test_causal_polarity_via_rule_engine_param(monkeypatch):
    """条目2（主路径）：rule_engine 传入 → 负向指标 delta>0 标削弱侧。"""
    graph = _FakeGraph(causal=[{"source": "阿尔法", "target": "贝塔",
                                "metric": "fatigue", "amount": 12.0}])
    _install_fake_llm(monkeypatch, [_GOOD])
    logs, log_fn = _logs()
    rep = asyncio.run(generate_report(
        session=_session(), graph=graph, rounds=_rounds_with_deltas(), log_fn=log_fn,
        rule_engine=RuleEngine.from_domain("military")))
    # rule_engine 存在但 states 为空 → 条目11 降级明示
    assert rep.summary.startswith("（量化数据缺失，以下为叙事模式报告）")
    assert rep.causal_summary and "削弱" in rep.causal_summary[0], \
        "fatigue +12 必须标削弱侧，不得标助益"


def test_causal_polarity_domain_pack_fallback(monkeypatch):
    """条目2（兜底路径）：未传 rule_engine 时按 states 域从规则包读 negative_metrics。"""
    states = {"a1": EntityState(id="a1", name="阿尔法", domain="military",
                                metrics={"strength": 30, "morale": 40, "supply": 20})}
    graph = _FakeGraph(causal=[{"source": "阿尔法", "target": "贝塔",
                                "metric": "fatigue", "amount": 12.0}])
    calls = _install_fake_llm(monkeypatch, [_GOOD])
    logs, log_fn = _logs()
    rep = asyncio.run(generate_report(
        session=_session(), graph=graph, rounds=_rounds_with_deltas(), log_fn=log_fn,
        states=states, thresholds={"strength": 15}))
    assert rep.causal_summary and "削弱" in rep.causal_summary[0]
    prompt = calls[0]["messages"][0].content
    assert "疲劳度 累积·削弱" in prompt


def test_truncation_retry_keeps_budget_and_adds_hint(monkeypatch):
    """条目4：疑似截断 → 保持预算 + 追加"紧凑完整"强化指令（不减半）。"""
    truncated = '{"narrative": "写到一半被截断'
    calls = _install_fake_llm(monkeypatch, [truncated, _GOOD])
    logs, log_fn = _logs()
    rep = asyncio.run(generate_report(
        session=_session(), graph=None, rounds=_rounds_with_deltas(), log_fn=log_fn))
    assert len(calls) == 2
    assert calls[1]["max_tokens"] == calls[0]["max_tokens"], "截断重试不得减半预算"
    assert "紧凑完整" in calls[1]["messages"][0].content
    assert rep.summary == "完整正文"


def test_non_truncated_failure_halves_budget(monkeypatch):
    """条目4：输出发散（括号闭合仍解析失败）→ 减半预算。"""
    junk = '这是解释文字 not json at all'
    calls = _install_fake_llm(monkeypatch, [junk, _GOOD])
    logs, log_fn = _logs()
    rep = asyncio.run(generate_report(
        session=_session(), graph=None, rounds=_rounds_with_deltas(), log_fn=log_fn))
    assert len(calls) == 2
    assert calls[1]["max_tokens"] < calls[0]["max_tokens"], "非截断失败才减半"
    assert rep.summary == "完整正文"


def test_missing_narrative_retries_and_empty_risks_filtered(monkeypatch):
    """条目9：dict 非空但无 narrative 键 → 进重试；全空风险条目过滤。"""
    partial = '{"risk_alerts": ["某风险"], "recommendations": []}'
    with_empty_risk = ('{"narrative": "正文", "conclusion": "c", '
                       '"risk_alerts": [{"风险标题": "", "具体触发机制/路径": "", "受影响方": ""}, '
                       '{"风险标题": "断供风险", "具体触发机制/路径": "管制→断供", "受影响方": "甲方"}], '
                       '"recommendations": []}')
    calls = _install_fake_llm(monkeypatch, [partial, with_empty_risk])
    logs, log_fn = _logs()
    rep = asyncio.run(generate_report(
        session=_session(), graph=None, rounds=_rounds_with_deltas(), log_fn=log_fn))
    assert len(calls) == 2, "缺 narrative 键必须进重试，不得放行"
    assert rep.risk_alerts == ["断供风险 | 管制→断供 | 甲方"], "全空条目过滤，无空管道串"


def test_all_fail_returns_consistent_default(monkeypatch):
    """条目4（尾）：三次失败 → default_report 占位，不与部分区块并存。"""
    calls = _install_fake_llm(monkeypatch, ['{"risk_alerts": ["x"]}'])
    logs, log_fn = _logs()
    rep = asyncio.run(generate_report(
        session=_session(), graph=None, rounds=_rounds_with_deltas(), log_fn=log_fn))
    assert len(calls) == 3
    assert "报告生成失败" in rep.summary
    assert rep.risk_alerts == [], "失败时不得残留部分解析区块"


def test_verdict_contradiction_annotated(monkeypatch):
    """条目5：裁决无胜者但叙事写"胜出" → 末尾追加一致性标注（只标注不改写）。"""
    states = {"a1": EntityState(id="a1", name="阿尔法", domain="military",
                                metrics={"strength": 30, "morale": 40, "supply": 20})}
    verdict = {"winners": [], "summary": "客观裁决：无实体达标", "entities": [],
               "targets": {"strength": 65}}
    bad = ('{"narrative": "阿尔法最终胜出，掌控全局。", "conclusion": "c", '
           '"risk_alerts": [], "recommendations": []}')
    _install_fake_llm(monkeypatch, [bad])
    logs, log_fn = _logs()
    rep = asyncio.run(generate_report(
        session=_session(), graph=None, rounds=_rounds_with_deltas(), log_fn=log_fn,
        states=states, thresholds={"strength": 15}, verdict=verdict,
        rule_engine=RuleEngine.from_domain("military")))
    assert "⚠" in rep.summary and "请以裁决为准" in rep.summary
    assert "阿尔法最终胜出" in rep.summary, "只标注不改写"


def test_verdict_no_contradiction_no_annotation(monkeypatch):
    """条目5（反向）：叙事无胜出断言 → 不标注；否定表述不误报。"""
    states = {"a1": EntityState(id="a1", name="阿尔法", domain="military",
                                metrics={"strength": 30, "morale": 40, "supply": 20})}
    verdict = {"winners": [], "summary": "客观裁决：无实体达标", "entities": [],
               "targets": {"strength": 65}}
    ok = ('{"narrative": "各方均未达成目标，局势仍存临界变量。", "conclusion": "c", '
          '"risk_alerts": [], "recommendations": []}')
    _install_fake_llm(monkeypatch, [ok])
    logs, log_fn = _logs()
    rep = asyncio.run(generate_report(
        session=_session(), graph=None, rounds=_rounds_with_deltas(), log_fn=log_fn,
        states=states, thresholds={"strength": 15}, verdict=verdict,
        rule_engine=RuleEngine.from_domain("military")))
    assert "⚠" not in rep.summary


def test_quant_anomaly_declared_in_summary(monkeypatch):
    """条目11：量化配置已注入但 states 为空 → log warning + summary 明示降级。"""
    _install_fake_llm(monkeypatch, [_GOOD])
    logs, log_fn = _logs()
    rep = asyncio.run(generate_report(
        session=_session(), graph=None, rounds=_rounds_with_deltas(), log_fn=log_fn,
        states=None, thresholds={"strength": 15}))
    assert rep.summary.startswith("（量化数据缺失，以下为叙事模式报告）")
    assert any("量化数据缺失" in m for _, m in logs)


def test_agent_overview_merges_registry_and_graph(monkeypatch):
    """条目12：注册中心（freq/理由）为主，图谱人格为辅，合并不覆盖。"""
    from strategy_forge.engine.entity_registry import EntityRegistry, RegisteredEntity
    reg = EntityRegistry()
    reg.entities["a1"] = RegisteredEntity(id="a1", name="阿尔法", type="组织",
                                          freq=5, decision="KEEP", reason="高频出现")
    reg.total = 1
    reg.kept = 1
    graph = _FakeGraph(agent_rows=[("agent-alpha-0001", "阿尔法", "冷峻多疑")])
    calls = _install_fake_llm(monkeypatch, [_GOOD])
    logs, log_fn = _logs()
    asyncio.run(generate_report(
        session=_session(), graph=graph, rounds=_rounds_with_deltas(), log_fn=log_fn,
        entity_registry=reg))
    prompt = calls[0]["messages"][0].content
    assert "freq=5" in prompt and "高频出现" in prompt, "注册中心信息不得被覆盖"
    assert "画像: 冷峻多疑" in prompt, "图谱人格作补充合并"


def test_turning_points_real_name_and_cn_metric(monkeypatch):
    """条目7：转折点事件用真名+中文指标；负向指标用"恶化/缓解"措辞。"""
    states = {"agent-alpha-0001": EntityState(
        id="agent-alpha-0001", name="阿尔法", domain="military",
        metrics={"strength": 30, "morale": 40, "supply": 20, "fatigue": 22})}
    rounds = [SimulationRound(round_number=1, actions=[
        SimulationAction(agent_id="agent-alpha-0001", action_type="strike",
                         content="持续空袭", metadata={"deltas": {"fatigue": 12.0,
                                                                 "strength": -5.0}}),
    ])]
    calls = _install_fake_llm(monkeypatch, [_GOOD])
    logs, log_fn = _logs()
    asyncio.run(generate_report(
        session=_session(), graph=None, rounds=rounds, log_fn=log_fn,
        states=states, thresholds={"strength": 15},
        rule_engine=RuleEngine.from_domain("military")))
    prompt = calls[0]["messages"][0].content
    assert "阿尔法 → 疲劳度: 恶化（累积）12" in prompt
    assert "军力: 骤降5" in prompt
    assert "agent-alpha-0001 →" not in prompt


# ─────────── 第二轮：报告调用级失败重试策略（E2E 报告三连败修复） ───────────

def test_format_failure_retry_keeps_budget_adds_hint_and_logs_detail(monkeypatch):
    """调用级非法 JSON → 保持预算 + 追加格式纠正指令 + 会话日志带错误详情。

    E2E 实测（qwen4-35b 报告三次连败 char 367/492/788，均远低于预算）：
    旧版归入"发散"分支减半预算同参重试——错误位置与预算无关，减半无意义
    还制造真截断风险；且会话日志只记类型名，UI 无法定位失败原因。
    """
    import strategy_forge.core.llm_client as llm_mod
    calls: list[dict] = []

    class _FailThenOk:
        def __init__(self, *a, **k):
            pass

        async def chat_json(self, messages, system=None, schema_name=None,
                            temperature=None, max_tokens=None):
            calls.append({"messages": messages, "max_tokens": max_tokens})
            if len(calls) == 1:
                raise RuntimeError(
                    "LLM 引擎结构化输出失败：model did not return valid JSON: "
                    "Expecting ',' delimiter: line 1 column 368 (char 367)")
            return _FakeResp(_GOOD)

    monkeypatch.setattr(llm_mod, "DeductionLLMClient", _FailThenOk)
    logs, log_fn = _logs()
    rep = asyncio.run(generate_report(
        session=_session(), graph=None, rounds=_rounds_with_deltas(), log_fn=log_fn))
    assert len(calls) == 2
    assert calls[1]["max_tokens"] == calls[0]["max_tokens"], "格式失败重试不得减半预算"
    assert "严格合法的 JSON" in calls[1]["messages"][0].content, "未追加格式纠正指令"
    assert rep.summary == "完整正文"
    fail_logs = [m for p, m in logs if p == "report" and "调用失败" in m]
    assert fail_logs and "valid JSON" in fail_logs[0], f"会话日志缺错误详情: {fail_logs}"


def test_connection_error_retry_halves_budget(monkeypatch):
    """连接类错误（非 JSON 格式问题）→ 保持旧减半策略（预算与故障无关但勿压垮请求端）。"""
    import strategy_forge.core.llm_client as llm_mod
    calls: list[dict] = []

    class _ConnFailThenOk:
        def __init__(self, *a, **k):
            pass

        async def chat_json(self, messages, system=None, schema_name=None,
                            temperature=None, max_tokens=None):
            calls.append({"messages": messages, "max_tokens": max_tokens})
            if len(calls) == 1:
                raise ConnectionError("无法连接到 LLM 服务")
            return _FakeResp(_GOOD)

    monkeypatch.setattr(llm_mod, "DeductionLLMClient", _ConnFailThenOk)
    logs, log_fn = _logs()
    rep = asyncio.run(generate_report(
        session=_session(), graph=None, rounds=_rounds_with_deltas(), log_fn=log_fn))
    assert len(calls) == 2
    assert calls[1]["max_tokens"] < calls[0]["max_tokens"], "非格式失败才减半"
    assert rep.summary == "完整正文"
