"""大国博弈 30 轮推演深度审查回归测试：四项代码修复。

背景：geo_strategy 域 30 轮量化推演（17 智能体/411 动作）的结果与日志
逐项对照代码审查，暴露四处缺陷，修复后以本文件固化行为。

覆盖：
1. _claims_victory 判据引用排除——「无实体满足全部胜利条件」与裁决一致，
   不得误报为胜出断言（旧版否定前缀仅回看 4 字，覆盖不到句首"无实体"）
2. compute_objective_verdict summary 无悬空分号——旧版 header 以"："
   结尾又与正文"；"join，产出「）：；无实体达标」
3. _sanitize_rule_text 截断护栏——半截准则（"补给优先，"）剥除悬挂尾标点
4. _is_descriptive_goal 描述性目标判定——预测型目标放宽收敛判据，
   竞争型目标行为不变
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

os.environ.setdefault("FORGE_PROVIDER", "lmstudio")
os.environ.setdefault("FORGE_EMBED_PROVIDER", "lmstudio")
_REPO_RULE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "rule")
os.environ["FORGE_RULE_DIR"] = os.path.abspath(_REPO_RULE_DIR)

from strategy_forge.engine.models import EntityState
from strategy_forge.engine.orchestrator import _is_descriptive_goal
from strategy_forge.engine.reporter import _claims_victory, compute_objective_verdict
from strategy_forge.engine.rule_engine import RuleEngine
from strategy_forge.engine.simulator import _sanitize_rule_text

# ── 1. 胜出断言检测：判据引用不得误报 ──

def test_claims_victory_criteria_reference_not_flagged():
    """「无实体满足全部胜利条件」与客观裁决一致，不是胜出断言。

    旧版否定前缀仅回看 4 字（"满足全部"无否定词），句首"无实体"够不着
    → 误报并给一致报告追加"叙事与裁决不一致"标注。
    """
    assert _claims_victory("无实体满足全部胜利条件") is False
    assert _claims_victory("胜利条件为 strength≥60 且 support_rate≥60") is False


def test_claims_victory_real_assertions_still_flagged():
    """真实胜出断言仍须命中（防修复过头变成恒 False）。"""
    assert _claims_victory("A公司最终胜出，完成市场垄断") is True
    assert _claims_victory("经判定，B方获得胜利") is True
    assert _claims_victory("C国达成目标") is True
    # 否定前缀保护仍生效
    assert _claims_victory("A公司未能胜出") is False


# ── 2. 裁决 summary：无悬空分号 ──

def test_verdict_summary_no_dangling_semicolon():
    """旧版「）：；无实体达标」悬空分号——header 须单独前置。"""
    winner = EntityState(id="w", name="胜方", domain="military",
                         metrics={"strength": 80, "morale": 70, "supply": 80})
    v = compute_objective_verdict(RuleEngine.from_domain("military"), {"w": winner})
    assert v is not None
    assert "：；" not in v["summary"], f"summary 含悬空分号: {v['summary']}"
    assert v["summary"].startswith("客观裁决（胜利条件：")


# ── 3. 准则截断护栏 ──

def test_sanitize_rule_text_strips_dangling_tail():
    """模型输出被 max_tokens 截断时剥除悬挂尾标点。"""
    assert _sanitize_rule_text("补给优先，") == "补给优先"
    assert _sanitize_rule_text("保持警惕；") == "保持警惕"
    assert _sanitize_rule_text("  聚焦核心利益。  ") == "聚焦核心利益"
    # 完整准则不受影响
    assert _sanitize_rule_text("外交手段优先于军事选项") == "外交手段优先于军事选项"


def test_sanitize_rule_text_pure_punctuation_becomes_empty():
    """剥后为空 → 调用方按无调整处理（防半截准则入库）。"""
    assert _sanitize_rule_text("，") == ""
    assert _sanitize_rule_text("，。；") == ""
    assert _sanitize_rule_text(None) == ""


def test_sanitize_rule_text_strips_markdown_and_multiline():
    """关思考后格式违规回吐：markdown 粗体 + 多行理由段落 → 取首行准则。

    实测 internal 通道回吐 "**准则：制裁之下，先固内需链再谋反制。**\n\n理由：…200字"
    ——整段入人格 prompt 每轮消费，行为锚点失效。
    """
    raw = "**准则：制裁之下，先固内需链再谋反制。**\n\n理由：当前无既有准则覆盖这一模式。" \
          "Delta已切断主要结算通道、出口企业大量违约——这是结构性冲击而非单一事件。"
    assert _sanitize_rule_text(raw) == "制裁之下，先固内需链再谋反制"


def test_sanitize_rule_text_caps_overlong():
    """超长回吐限长 60 字：优先句读截断，无句读硬截。"""
    long_with_punct = "第一条准则内容。" + "填充" * 40  # >60 字，含句号
    out = _sanitize_rule_text(long_with_punct)
    assert len(out) <= 60
    long_no_punct = "无标点" * 40  # >60 字无句读
    out2 = _sanitize_rule_text(long_no_punct)
    assert len(out2) <= 60
    # 句读在截断窗口内 → 句读处截断（不硬切半词；尾随句号按既有约定剥除）
    boundary = "填" * 35 + "。" + "填" * 30
    assert _sanitize_rule_text(boundary) == "填" * 35


# ── 4. 描述性目标判定 ──

def test_descriptive_goal_detection():
    """预测型目标（问局势走向）放宽收敛判据；竞争型目标行为不变。"""
    # 描述性：命中局势/趋势/走向等且无竞争标记
    assert _is_descriptive_goal(["6个月后的世界局势"]) is True
    assert _is_descriptive_goal(["各国外交关系的演变"]) is True
    assert _is_descriptive_goal(["中东局势走向展望"]) is True
    # 竞争型：含"谁/胜出/淘汰"等标记 → 判据不变
    assert _is_descriptive_goal(["谁会赢得中美博弈"]) is False
    assert _is_descriptive_goal(["哪方最终胜出"]) is False
    assert _is_descriptive_goal(["A公司成为市场垄断者"]) is False
    # 边界：空目标 / 无标记文本
    assert _is_descriptive_goal([]) is False
    assert _is_descriptive_goal(None) is False
    assert _is_descriptive_goal(["维东国之变"]) is False
