"""架构改造·阶段 3 回归测试：模拟模式分叉（game / forecast）。

背景：博弈框架此前强加于所有用例——"6个月后的世界局势"这类描述性/
预测型问题被胜负框架承接（收敛检查催促摊牌、报告写成胜负裁决书）。
阶段 3 把模式判定正式化：goal_utils.is_descriptive_goal 单一事实源
（收敛检查/导演反馈/评估层 D4/报告注入共用），报告裁决注入按模式
分叉——forecast 模式下降级为量化参照，报告重心回到核心问题。

覆盖：
1. _build_verdict_text：game 模式硬性规则 / forecast 模式提示与一致性
   规则 / 无裁决降级文本 / 实体行（达标/淘汰/未达标）两模式保持
2. generate_report 签名契约：simulation_mode 参数存在（防误删）
3. 模式判定与报告分叉的联动：描述性问题 → forecast 文本形态
"""
import inspect
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

os.environ.setdefault("FORGE_PROVIDER", "lmstudio")
os.environ.setdefault("FORGE_EMBED_PROVIDER", "lmstudio")
_REPO_RULE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "rule")
os.environ["FORGE_RULE_DIR"] = os.path.abspath(_REPO_RULE_DIR)

from strategy_forge.core.goal_utils import is_descriptive_goal
from strategy_forge.engine.reporter import _build_verdict_text, generate_report

_VERDICT = {
    "summary": "客观裁决（胜利条件：…）：无实体达标",
    "entities": [
        {"name": "甲国", "success": False, "win_score": 0.97, "cost": 0.4, "alive": True},
        {"name": "乙国", "success": False, "win_score": 0.5, "cost": 0.8, "alive": False},
        {"name": "丙国", "success": True, "win_score": 1.0, "cost": 0.2, "alive": True},
    ],
}


def test_verdict_text_no_verdict():
    """无裁决：两模式同一降级文本，禁止虚构胜负。"""
    t_game = _build_verdict_text(None, "game")
    t_fc = _build_verdict_text(None, "forecast")
    assert "未注入客观裁决" in t_game
    assert t_game == t_fc


def test_verdict_text_game_mode():
    """game 模式：胜负事实唯一权威 + 硬性一致规则，无模式提示。"""
    t = _build_verdict_text(_VERDICT, "game")
    assert "硬性规则" in t
    assert "模式提示" not in t
    # 实体三态标注保持
    assert "✔ 达标" in t and "✘ 已淘汰" in t and "✘ 未达标" in t
    assert "win_score=0.97" in t


def test_verdict_text_forecast_mode():
    """forecast 模式：裁决降级为量化参照，报告重心回到核心问题。"""
    t = _build_verdict_text(_VERDICT, "forecast")
    assert "模式提示" in t
    assert "局势预测型" in t
    assert "不得把报告写成胜负裁决书" in t
    assert "一致性规则" in t
    # game 专属的胜负硬性规则不出现
    assert "硬性规则" not in t
    # 实体行仍保留（达标状态引用须一致）
    assert "✔ 达标" in t and "✘ 已淘汰" in t


def test_mode_detection_drives_framing():
    """联动：描述性问题判为 forecast → 报告文本为 forecast 形态。

    模式判定（goal_utils）与报告分叉（reporter）必须同向——判定为
    描述性时注入文本必须带模式提示，否则用户的问题仍被胜负框架承接。
    """
    goals_desc = ["6个月后的世界局势"]
    goals_game = ["谁会最终胜出"]
    assert is_descriptive_goal(goals_desc) is True
    assert is_descriptive_goal(goals_game) is False
    # 模拟 orchestrator 的分派：描述性 → forecast
    mode = "forecast" if is_descriptive_goal(goals_desc) else "game"
    assert "模式提示" in _build_verdict_text(_VERDICT, mode)
    mode = "forecast" if is_descriptive_goal(goals_game) else "game"
    assert "模式提示" not in _build_verdict_text(_VERDICT, mode)


def test_generate_report_signature_contract():
    """generate_report 必须保留 simulation_mode 参数（默认 game）。"""
    sig = inspect.signature(generate_report)
    assert "simulation_mode" in sig.parameters
    assert sig.parameters["simulation_mode"].default == "game"
