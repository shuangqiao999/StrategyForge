# -*- coding: utf-8 -*-
"""E6 回归测试：客观裁决注入（compute_objective_verdict + prompt 占位符）。

背景：judge() 此前唯一调用方是优化器，主报告的 LLM 胜负结论与阈值判定
无一致性机制。修复后 phase5/优化器代表性报告均注入确定性裁决。

覆盖：
1. 达标/未达标实体正确标记，winners/losers/summary 完整
2. 无结构化胜利条件 → None（不退化为误导性裁决）
3. rule_engine 为 None / states 为空 → None
4. 报告 prompt 模板含 $objective_verdict 占位符（防误删）
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

os.environ.setdefault("FORGE_PROVIDER", "lmstudio")
os.environ.setdefault("FORGE_EMBED_PROVIDER", "lmstudio")
# 让 rule_templates 从仓库 data/rule 加载（而非用户数据目录）
_REPO_RULE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "rule")
os.environ["FORGE_RULE_DIR"] = os.path.abspath(_REPO_RULE_DIR)

from strategy_forge.engine.models import EntityState
from strategy_forge.engine.reporter import compute_objective_verdict
from strategy_forge.engine.rule_engine import RuleEngine


def _states():
    winner = EntityState(id="w", name="胜方", domain="military",
                         metrics={"strength": 80, "morale": 70, "supply": 80})
    loser = EntityState(id="l", name="败方", domain="military",
                        metrics={"strength": 30, "morale": 40, "supply": 20})
    return {"w": winner, "l": loser}


def test_verdict_marks_winners_and_losers():
    re = RuleEngine.from_domain("military")
    v = compute_objective_verdict(re, _states())
    assert v is not None, "military 包有 win_targets，必须产出裁决"
    assert "胜方" in v["winners"]
    assert "败方" in v["losers"]
    by_name = {e["name"]: e for e in v["entities"]}
    assert by_name["胜方"]["success"] is True
    assert by_name["败方"]["success"] is False
    # 裁决须含阈值描述（strength≥65 等）供 prompt 注入
    assert "strength" in v["threshold_desc"]
    assert "客观裁决" in v["summary"] or "胜利条件" in v["summary"]


def test_verdict_none_without_targets():
    """无结构化胜利条件 → None，避免退化为全指标平均的误导结论。"""
    re = RuleEngine.from_domain("military")
    re.pack["win_targets"] = {}
    assert compute_objective_verdict(re, _states()) is None


def test_verdict_none_on_empty_inputs():
    re = RuleEngine.from_domain("military")
    assert compute_objective_verdict(None, _states()) is None
    assert compute_objective_verdict(re, {}) is None


def test_prompt_template_has_verdict_section():
    """_REPORT_PROMPT 必须保留 $objective_verdict 占位符（Template.substitute
    缺键会抛 KeyError——此测试防模板/注入两侧不同步）。"""
    from strategy_forge.engine import reporter
    assert "$objective_verdict" in reporter._REPORT_PROMPT
