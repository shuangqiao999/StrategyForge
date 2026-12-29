"""推演前目标（pre_goal）文本归一化：问句 → 结果目标。

问题：用户常以问句形式书写目标（如「谁会掌权？」）。问句是开放性问题
而非可收敛的结果目标——推演引擎将其作为不可变目标注入智能体，并回退
用作胜利条件（routes.py win_condition），但问句无法被裁决为"已达成"，
推演因此漂浮到"无实体达标"（实测「维东国之变」种子 + 「谁会掌权？」
8 轮不收敛）。

策略（确定性改写，不依赖 LLM）：
1. 去除尾部问号与句末语气词（吗/呢/吧）；
2. 以疑问词开头（谁/什么/是否/如何/为什么…）→ 前缀「明确」；
   其余问句 → 前缀「明确：」；
3. 非问句原样返回（陈述式目标不被改写）。

示例：「谁会掌权？」→「明确谁会掌权」——语法通顺且可裁决（推演必须
产出关于谁掌权的明确结论）。
"""
from __future__ import annotations

_QUESTION_MARKS = "？?"
_SENTENCE_FINAL_PARTICLES = "吗呢吧"
_QUESTION_STARTERS = (
    "谁", "什么", "哪", "哪些", "哪个", "是否", "可否", "能否", "会不会",
    "是不是", "有没有", "如何", "怎样", "怎么", "为什么", "多少", "何时",
)


def is_question_form(text: str) -> bool:
    """判断文本是否为问句（含问号 / 疑问词开头 / 句末语气词收尾）。"""
    t = (text or "").strip()
    if not t:
        return False
    if any(m in t for m in _QUESTION_MARKS):
        return True
    if t.startswith(_QUESTION_STARTERS):
        return True
    # 无问号的句末语气词："政府会倒台吗"
    body = t.rstrip(_QUESTION_MARKS)
    return bool(body) and body[-1] in _SENTENCE_FINAL_PARTICLES


def normalize_pre_goal(text: str) -> str:
    """问句目标改写为结果目标；非问句原样返回（仅去首尾空白）。"""
    t = (text or "").strip()
    if not t or not is_question_form(t):
        return t
    body = t.rstrip(_QUESTION_MARKS).rstrip()
    while body and body[-1] in _SENTENCE_FINAL_PARTICLES:
        body = body[:-1].rstrip()
    if not body:
        return t  # 纯问号/无实义文本：原样返回，不产出空目标
    if body.startswith(_QUESTION_STARTERS):
        return "明确" + body
    return "明确：" + body


def normalize_pre_goals(goals: list[str] | None) -> list[str]:
    """批量归一化（保序、去空、去重）。"""
    out: list[str] = []
    for g in goals or []:
        n = normalize_pre_goal(str(g))
        if n and n not in out:
            out.append(n)
    return out


# ── 描述性/预测型目标判定 ──
# 此类目标问的是"局势会怎样"而非"谁胜出"：收敛判据、导演反馈与胜负
# 框架都不应强加"决定性摊牌/淘汰裁决"。实测「6个月后的世界局势」在
# 竞争性判据下 9 次收敛检查全未收敛，导演反馈反复催促摊牌，与描述性
# 问题错位。评估层（deduction_eval）与编排器（orchestrator）共用本判定，
# 置于 goal_utils 而非 orchestrator，避免 evaluator→orchestrator 循环导入。
_DESCRIPTIVE_MARKERS = ("局势", "形势", "趋势", "走向", "展望", "前景",
                        "影响", "演变", "格局", "态势", "发展脉络")
_COMPETITIVE_MARKERS = ("谁", "哪方", "哪个国家", "胜出", "胜负", "赢家",
                        "战胜", "击败", "淘汰", "达成目标", "胜利")


def is_descriptive_goal(goals: list[str] | None) -> bool:
    """目标是否描述性/预测型（问局势走向而非胜负归属）。

    保守判定：含竞争性标记（谁/胜出/淘汰…）一律视为竞争型；仅当命中
    描述性标记（局势/趋势/走向…）且无竞争标记时才视为描述型。
    空目标返回 False（无目标时不做模式分流）。
    """
    text = "；".join(goals or [])
    if not text:
        return False
    if any(m in text for m in _COMPETITIVE_MARKERS):
        return False
    return any(m in text for m in _DESCRIPTIVE_MARKERS)
