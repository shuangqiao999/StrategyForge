# -*- coding: utf-8 -*-
"""P2 回归测试：_intel_exposed 内部标记泄漏 + history 语义统一。

背景（审计）：intel_gather 的 target_effects 含 `_intel_exposed` 标记（交互层
供 _grant_intel_bonuses 消费），但逐实体 apply_delta 路径把它写进了
state.metrics + history → 经 to_prompt_context 泄漏进决策 LLM prompt、污染
health_score，且与 bulk 路径（只结算白名单真实指标）行为不一致。

覆盖：
1. apply_delta 跳过下划线前缀键（metrics/history 均不写入）
2. 标记仍在 interactions 层流转（_grant_intel_bonuses 依赖）
3. 因果反馈文本不渲染内部标记
4. history 只记真实变化，钳制命中时 delta=实际变化量（与 bulk 对齐）
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

os.environ.setdefault("FORGE_PROVIDER", "lmstudio")
os.environ.setdefault("FORGE_EMBED_PROVIDER", "lmstudio")
_REPO_RULE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "rule")
os.environ["FORGE_RULE_DIR"] = os.path.abspath(_REPO_RULE_DIR)

from strategy_forge.engine.models import EntityState
from strategy_forge.engine.rule_engine import RuleEngine


def _mk(name="A", metrics=None):
    return EntityState(id=name.lower(), name=name, domain="military",
                       metrics=dict(metrics or {"strength": 50, "morale": 50, "supply": 50}))


def test_apply_delta_skips_marker_keys():
    st = _mk()
    st.apply_delta("_intel_exposed", 1.0, 0.0, 100.0, round_number=1)
    assert "_intel_exposed" not in st.metrics, "内部标记不得写入 metrics"
    assert st.history == [], "内部标记不得写入 history"


def test_apply_deltas_mixed_keys():
    st = _mk()
    st.apply_deltas({"strength": -10.0, "_intel_exposed": 1.0}, round_number=1)
    assert st.metrics["strength"] == 40.0
    assert "_intel_exposed" not in st.metrics
    assert len(st.history) == 1
    assert st.history[0]["metric"] == "strength"


def test_marker_still_flows_in_interactions():
    """标记在 interactions 层必须保留——_grant_intel_bonuses 依赖它授予信息优势。"""
    re = RuleEngine.from_domain("military")
    st_a, st_b = _mk("甲方"), _mk("乙方")
    states = {st_a.id: st_a, st_b.id: st_b}
    name_to_id = {"甲方": st_a.id, "乙方": st_b.id}
    _deltas, interactions = re.resolve_round(
        states, [{"actor_id": st_a.id, "action_type": "intel_gather",
                  "intensity": 1.0, "target": "乙方"}],
        name_to_id, None, collect_interactions=True)
    assert interactions, "intel_gather 应产生交互记录"
    assert any("_intel_exposed" in str(it.get("deltas", {})) for it in interactions), \
        "交互层必须保留 _intel_exposed 标记（信息优势判定依赖）"


def test_causal_feedback_filters_markers():
    from strategy_forge.engine.simulator import _build_causal_feedback
    text = _build_causal_feedback(
        actor_id="a", actor_name="甲方", action="intel_gather",
        target_id="b", target_name="乙方",
        my_deltas={"strength": -5.0, "_intel_exposed": 1.0},
        target_deltas={"_intel_exposed": 1.0},
        auto_deltas={"_internal_flag": 2.0},
        event_history=[], round_number=1, name_to_id={})
    assert "_intel_exposed" not in text
    assert "_internal_flag" not in text
    # 真实指标仍正常渲染
    assert "strength" in text or "军力" in text or "力量" in text


def test_history_records_actual_change_on_clamp():
    """钳制命中：delta 记实际变化量；零变化不记录（与 bulk 路径语义对齐）。"""
    st = _mk(metrics={"strength": 98.0})
    st.apply_delta("strength", 5.0, 0.0, 100.0, round_number=1)  # 钳制到 100
    assert st.metrics["strength"] == 100.0
    assert len(st.history) == 1
    assert st.history[0]["delta"] == 2.0, "旧版会记录自相矛盾的 delta=5/old=98/new=100"
    st.apply_delta("strength", 5.0, 0.0, 100.0, round_number=2)  # 已在上限，零变化
    assert len(st.history) == 1, "零变化不得产生 history 条目"


def test_health_score_not_polluted_by_marker():
    re = RuleEngine.from_domain("military")
    clean = _mk(metrics={"strength": 50, "morale": 50, "supply": 50})
    polluted = _mk(metrics={"strength": 50, "morale": 50, "supply": 50,
                            "_intel_exposed": 100.0})
    s_clean = re.health_score(clean)
    s_polluted = re.health_score(polluted)
    assert abs(s_clean - s_polluted) < 1e-9, \
        "内部标记不得影响 health_score（旧版按正向指标计入均值）"
