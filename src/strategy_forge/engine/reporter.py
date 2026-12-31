"""Phase 5: Report Generation — analyze simulation results, produce structured report."""
from __future__ import annotations

import logging
import os
import re
from collections.abc import Callable
from string import Template
from typing import Any

from strategy_forge.storage.graph_store import DeductionGraphStore

from ._utils import extract_text
from .models import DeductionReport, DeductionSession, SimulationRound

logger = logging.getLogger(__name__)

_REPORT_PROMPT = """你是一位高级战略分析专家。你面前的资料，来自模拟推演的完整记录——涵盖军事、商业、科技与政治博弈。你的任务不是罗列数据，而是从这些纷繁的迹象中，剥离出最精准、最克制、最具指向性的方向性判断。言必有据，不夸大，不臆测。

## 核心写作法则（决定报告质量，逐条强制执行）
1. **因果链闭环 + 事件锚定**：每一条战略判断必须引用下方「关键事件序列」中的至少一个[事件N]，并以「动作→机制→结果→反制」的因果链展开。核心判断格式："[事件N]中A的[动作] → 直接导致B的[领域]发生[变化] → 迫使B转而[反制]"。次要事件可简写为"[事件N]中A的[动作] → 导致[结果]，进而使B陷入[困境]"。严禁"A施压B"的扁平句。
2. **段落即战略维度**：正文必须按博弈维度/主题逻辑分段，维度名应从当前推演的实际主题中提炼，不预设固定分类。例如：技术路线之争、供应链重组、市场格局重塑、联盟与分化、成本与效率博弈、生态位争夺等。每段用 `### 维度名` 作为小标题。每段聚焦1-2个主要行为体。这是输出的**强制格式要求**，不是提示词的元指令。
3. **必须写出"战略困境"**：至少为 3 个不同阵营的行为体写出得损失衡分析。句式模板："某方为获取[收益]，不得不承受[代价/风险]"，或"某方虽在[领域A]占优，但在[领域B]已逼近临界点"。注意：模板中的"某方"必须替换为具体实体名，禁止在正文中输出"X"或"某方"等模糊占位符。
4. **行业一致性与实体保真**：描述实体行为时必须遵守两大约束：
   - 研发方向必须与实体行业属性严格一致。车企研发可涉及智驾/三电/制造，芯片企业研发可涉及制程/架构/算力，零售/消费品企业研发只能涉及产品迭代/供应链数字化/用户运营，不得跨行业套用研发术语。
   - 合作关系（如联合、partner、联盟）的描述必须与下方「关键事件序列」中的对应[事件N]完全一致，不得替换合作对象。如果[语义召回]事件标注了合作对象，以该标注为准。
5. **语气与节奏**：克制、事实稠密，但允许使用"倒逼""对冲""临界点"等有张力的动词。每段控制在6行以内，避免堆砌形容词。
6. **多方平衡视角**：避免单向"某方全面胜出/衰落"的叙事。各方均有优势与制约，必须给出对手视角。
7. **区分事实与推测**：只有推演数据/因果归因支持的才作为判断陈述；不确定的用"可能/或将/存在风险"表述，不要写成既成事实。
8. **避免极端断言**：禁止出现"完全孤立""社会崩溃""彻底失败"等表述——此类只能作为风险情景谨慎提及，不作为结论。
9. **区分"自述意图"与"实际结算"（硬性规则）**：关键事件序列中，每条事件的前半段是参与者**自述的意图/rationale**，结尾括号内的数值变化（如 `（军力 -3.0，士气 +1.0）`）才是**本轮实际结算的结果**；**结尾没有括号的事件表示该行动本轮未产生任何实际数值结算**。叙述与因果判断必须以括号内实际结算为准——若某方宣称"军事打击/技术封锁"但事件没有结算括号、或括号内没有对应指标变化，只能表述为"试图施压/表态/未能达成"，严禁把未结算的意图写成既成事实。
10. **指标时序一致性（硬性规则）**：全局态势数据中每个实体标注了「首值→末值（最低值）」。若某实体关键指标已从高位跌至低位（如军力 18→0），严禁在叙述中称其"占据主动/保持优势/稳占上风"，必须如实反映其衰落/逼近淘汰线；结论必须与数值时序严格一致。
11. **win_score/裁决分语义（硬性规则）**：客观裁决中的 win_score 是"各胜利指标相对阈值的平均逼近度"（0-1 连续分），仅反映达标程度，**不是胜负判据**——win_score 高≠达标/获胜（达标须满足胜利条件且未被淘汰）。正文若提及实体强弱排名或引用裁决分数，必须明示这一区别；严禁把高 win_score 表述为"已获胜/已达标/最终赢家"。

## 推演基础信息
- 标题: $title · 领域: $domain · 轮次: $round_count
- 智能体数量: $agent_count · 不可变目标: $immutable_goals

## 智能体概览
$agent_overview

## 关键关系网络（图谱按权重）
$key_relations

## 关键事件序列（精选·必须引用）
$key_events

## 行动时序（Agent→事件，跨轮）
$action_timeline

## 全局态势数据（每实体各指标的定性档位与趋势，及淘汰线参考）
$quantified_context

## 客观裁决（规则引擎确定性判定——胜负事实的唯一权威）
$objective_verdict

## 确定性因果归因（源→目标 的影响方向与强度）
$causal_attribution

## 重点转折事件（方向性变化最剧烈的3个事件）
$turning_points

---

## 输出格式（严格遵守 JSON）
返回 JSON，包含四个字段：

1. **"narrative"**：完整推演报告（800-2000字）。
   - **硬性要求**：正文必须至少引用 3 条下方「关键事件序列」中的[事件N]编号，作为因果链锚点。
   - **硬性要求**：正文每个维度段落**必须**以 `### 维度名` 开头（如 `### 科技竞赛`、`### 区域安全`），禁止写成无标题的平铺段落。
   - 开篇（150字内）：作为全文第一个 `###` 段落之前的引入段，直接点明全局核心矛盾与主要博弈轴线。禁用"报告显示""推演表明""第X轮推演中"等废话。
   - 正文：按战略维度分段，每段以 `### ` 开头。因果句格式：`[事件N]中A的[动作] → B的[领域]发生[变化] → 迫使B[反制]`。
   - 结尾（150字内）：总览系统级风险与胜负手临界点。
   - 严禁输出任何具体数值/评分，不得出现 JSON、表格或项目符号列表。

   正确正文格式示例：
   ```
   开篇引入段（无标题，直接进入分析）...

   ### 核心博弈维度一
   [事件4]中A方的关键动作 → 直接导致B方的关键指标发生方向性变化 → 迫使B方转而采取反制策略（[事件7]），试图以优势对冲风险。B方虽在某领域占优，但在另一领域已逼近临界点，不得不承受调整的代价。

   ### 核心博弈维度二
   [事件2]中C方的主动出击 → 直接导致D方的既有优势被稀释 → 迫使E方调整姿态应对连锁反应（[事件10]）...
   ```

2. **"risk_alerts"**：输出 3~5 条。格式：`{风险标题} | {具体触发机制/路径} | {受影响方}`。narrative 中已分析过的风险场景必须在 risk_alerts 中逐一展开触发链，不得遗漏。必须写明"如何触发"的因果链条，而非重复"存在风险"或"导致受损"的表象。
   - 错误示例："供应链风险 | 连续削弱 | 某方"（只写了影响，不是触发路径）
   - 正确示例（供应链/地缘场景）："资源断供风险 | 外部管制扩至关键环节 → 切断核心供应通路 → 产能受限 | 受影响的实体"
   - 正确示例（商业竞争场景）："资金链断裂风险 | 连续价格战消耗现金流 → 融资窗口关闭 → 无法覆盖固定成本 → 流动性枯竭 | 受影响的实体"
   - 直接陈述事实，不前置"可能/或将"。

3. **"recommendations"**：最多5条。格式：`{针对方}→{具体动作}→{预期机制与效果}`。不写"建议""应""需要"等虚词，每条不超过40字。
   - 正确示例："甲方→暂停扩张转向补充资源→预期2轮内恢复至安全水平，避免越过淘汰线"

4. **"conclusion"**：150-250字。首句必须以"虽然…但是…"结构开头，点明全局胜负手与临界变量。不得照抄 narrative 的句子，是更高层的凝练总结。不含具体数值，区分事实与推测。
   - 正确示例（提炼总结，不照抄 narrative）：
     "虽然甲方凭借前期攻势确立了阶段性优势，但其核心资源的持续消耗已逼近临界线。全局胜负手不在于一时的局部得失，而在于谁能率先打破消耗战的僵局。第三方斡旋虽延缓了冲突升级，却无法改变资源对抗的本质逻辑。"
   - 错误示例（照抄 narrative 的事件复述，不推荐）：
     "甲方在第3轮发动猛攻，迫使乙方转入防御，丙方继续外交斡旋，各方陷入僵持。"（这只是复述事件，不是总结）

只返回纯 JSON，不要 markdown 代码块，不要注释。
- 正文中禁止出现"X"、"某方"等模糊占位符，所有战略判断必须指明具体行为体名称。"""

_REPORT_PROMPT_NARRATIVE = """你是一位实事求是的新闻作者。基于以下角色档案、事件序列和行动时序，将推演过程撰写为一篇客观纪实的新闻稿——只整理和还原已经发生的事实，不虚构、不渲染、不臆测，言必有据。

## 推演核心问题（最高优先级——报道必须给出明确答案）
$immutable_goals

## 写作要求（新闻稿体·实事求是·逐条强制执行）
1. 以新闻稿体写作——客观、平实、时序清晰，有导语、有主体、有结语。不是文学故事，不是分析报告，不是抒情散文，也不是堆砌形容词的简报。
2. 导语（首段，150字内）：用一段话交代核心结果——谁、做了什么、最终格局如何（直接回应「推演核心问题」），让读者只读首段即知全局。
3. 主体：按时间顺序或主题逻辑组织关键事实。每条论断必须可追溯到下方「关键事件序列」中的具体事件（以 [轮N] 或事件原文锚定）。只写实际发生的关键行动与转折，过程性细节从简。
4. **禁止虚构（硬性规则）**：不得虚构事件记录之外的任何对话、内心独白、心理活动、场景细节或因果关系。角色档案仅用于理解角色身份与立场，不得据此编造其未说过的话、未做的心理或未采取的行动。一切陈述必须以事件序列、行动时序或角色档案中实际存在的信息为依据。
5. **区分事实与推测（硬性规则）**：已发生的事件作为事实陈述；对走向或影响的判断须用"预示/或可能/存在…风险"等措辞标注，不得写成既成事实。
6. **结局判定必须明确且有据（硬性规则）**：结语必须对「推演核心问题」给出明确判定——点名具体的人/方及其凭借的关键行动（必须来自事件序列）。禁止用"未来充满不确定性""斗争仍未结束"等模糊表述回避判定；若局势胶着，也必须指出当前最占优的一方及其决定性筹码。判定不得与事件矛盾——
   - 若某角色在事件中遭到公开指控、证据揭露或攻击，且事件序列中不存在其澄清/反制/翻盘事件，该角色**不能**被写成最终赢家；
   - 赢家的结果必须能追溯到其实际做过的行动（结盟、反制、掌握筹码），禁止凭空赋予其未发生的成果；
   - 事件中已出现的重大线索（背叛、秘密、通敌、渗透、并购威胁等）必须交代后果，哪怕一句话，禁止悬空蒸发。
7. **现实性（硬性规则）**：报道必须符合现实事物的发展规律——
   - 禁止超现实桥段：黑客奇迹、凭空出现的巨额资金、一夜掌控他人系统、"底层代码"式的万能筹码；
   - 权力/控制权的转移必须通过现实中可行的路径呈现（股权、投票、法律程序、联盟倒戈、舆论压力），不能靠宣称完成；
   - 已死亡或已退场的人物不得在其死亡/退场之后再有任何行动或表态；
   - 避免"降维打击""绝对控制"等夸张修辞，用克制、准确的现实语言描述力量对比的变化。
8. 避免宏大叙事词汇。禁止使用"胜利""灵魂""升华""永恒""神圣""注定""命运的齿轮"等过度拔高的词。保持克制、冷静、准确的新闻语调。
9. 同一角色在多个轮次做了类似的事，只报道最具决定性的一次，不反复罗列同一行为模式。
10. $output_length 字左右。

## 行文示例
好的行文（客观、时序、可追溯）：
  "3月15日，Alex同意收购要约，结束长达三年的独立上市之争。此前两日，董事会以7比2通过该决议；主要股东B基金在最终表决前撤回了反对意见。"
不好的行文（虚构对话、抒情心理）：
  "深夜的天台上，Alex望着霓虹出神，想起三年前的誓言，心中五味杂陈。收购——这个决定将改变他的命运。"

## 角色档案（仅用于理解身份与立场，不得据此虚构言行）
$agent_overview

## 人格演变轨迹（推演中真实发生的信念/准则变化，按轮次）
$personality_evolution

## 关键事件序列（按轮次，含开局锚点/高冲突事件/近期事件——结局判定的证据基础）
$key_events

## 行动时序
$action_timeline

## 语义召回关键事件（跨轮重要事件，必须纳入）
$key_recall

## 输出 JSON（纯 JSON，不要 markdown）
{
  "narrative": "新闻稿正文（导语→主体→结语；客观时序，每条论断可追溯到事件，结尾以明确判定收束核心问题）",
  "character_arcs": ["角色A: 关键行动与最终结局（据事件序列）", "角色B: …"],
  "conclusion": "结语（200字内）。第一句必须直接回答「推演核心问题」——点名具体的人/方及其凭借的关键行动（须来自事件序列）；随后客观收束全局格局与走向。禁止回避式结论，禁止虚构。"
}
character_arcs 规则：仅陈述角色在事件序列中实际做出的关键行动与由此导致的结局（事实性摘要），不得虚构心理或动机；若「人格演变轨迹」非空，须与其中真实发生的准则变化方向一致。

只返回纯 JSON，不要 markdown 代码块。"""


_CONFLICT_KW = (
    "指控", "揭露", "背叛", "录音", "泄露", "泄漏", "攻击", "对抗", "威胁",
    "并购", "收购", "罢免", "起诉", "诉讼", "摊牌", "决裂", "反制", "曝光",
    "架空", "逼宫", "收买", "渗透", "通敌", "举报", "证据", "秘密资金",
    "情报交易", "联盟", "联合", "翻盘", "夺权", "继承权", "遗嘱",
)

_TREND_KW = (
    "迭代", "升级", "研发", "投入", "布局", "合作", "调整", "优化",
    "推动", "推进", "建设", "构建", "建立", "启动", "部署", "发布",
    "投资", "融资", "扩产", "招聘", "培训", "签约", "交付", "上线",
    "谈判", "协商", "提议", "建议", "申请", "批准", "授权", "签署",
)

# 指标英文名→中文名映射（与 simulator._METRIC_NAME 一致）。提升到模块级，
# 供量化摘要/结算括号/因果归因/转折事件共用，保证 prompt 各段口径一致。
_METRIC_NAME_CN: dict[str, str] = {
    "strength": "军力", "morale": "士气", "supply": "补给", "fatigue": "疲劳度",
    "leadership": "领导力", "market_share": "市场份额", "cash_flow": "现金流",
    "brand": "品牌", "rnd": "研发", "supply_chain": "供应链",
    "support_rate": "支持率", "economy": "经济", "unity": "团结度",
    "intl_relations": "国际关系", "legislative_power": "立法权",
    "population": "人口", "resources": "资源", "pollution": "污染",
    "biodiversity": "生物多样性", "stability": "稳定性",
    "employment": "就业", "infrastructure": "基础设施", "finance": "财政",
    "satisfaction": "满意度", "tech_lead": "技术领先", "chip_stock": "芯片储备",
    "talent_pool": "人才池", "patent_barrier": "专利壁垒",
    "commercialization": "商业化", "narrative_dominance": "舆情主导",
    "public_trust": "公信力", "polarization": "极化度", "media_reach": "媒体触达",
}

# 量化摘要每实体注入的关键指标上限（逼近淘汰线 ∪ 胜利条件指标，去重后封顶）
_QUANT_METRIC_CAP = 8

# JSON 解析失败且疑似截断时，追加到 prompt 的强化指令
_TRUNCATION_HINT = (
    "\n\n【重要】上一次输出因长度超限被截断，JSON 不完整无法解析。本次必须："
    "1) 输出紧凑完整的 JSON——所有括号必须闭合，前后不得有任何解释文字；"
    "2) 控制正文长度、不要发散，确保一次性输出完整可解析的 JSON。")

# 调用级失败（模型输出非法 JSON，解析错误位置远低于输出预算）时追加的纠正指令。
# E2E 实测（qwen4-35b，报告三次连败 char 367/492/788）：本地模型偶发在 JSON
# 字符串内输出未转义换行/杂散字符——同参重试几乎必然复现同型非法格式。
_FORMAT_HINT = (
    "\n\n【重要】上一次输出不是合法 JSON，无法解析（错误位置远在输出末尾之前，"
    "不是长度问题）。本次必须："
    "1) 只输出严格合法的 JSON：字符串内的换行/引号/制表符必须转义为 \\n、\\\"、\\t；"
    "2) 不得输出注释、尾逗号、单引号；JSON 前后不得有任何解释文字。")

# 客观裁决一致性后置校验用：胜出断言关键词 + 否定前缀（命中否定则不算断言）
_WIN_CLAIM_KW = ("胜出", "获胜", "胜利", "达成目标")
_WIN_NEG_PREFIX = ("未能", "没有", "无从", "难以", "不得", "绝不", "未", "没")
# 胜利关键词后接这些词 = 引用判据本身而非胜出断言（"无实体满足全部胜利
# 条件"与裁决一致，旧版却误报并追加"叙事与裁决不一致"标注——否定前缀
# 仅回看 4 字，覆盖不到句首的"无实体"）
_WIN_CRITERIA_REF = ("条件", "指标", "阈值", "判据", "标准")


def _metric_cn(metric: str) -> str:
    """指标英文键→中文名（无映射时原样返回）。"""
    return _METRIC_NAME_CN.get(metric, metric)


def _settlement_suffix(deltas: Any) -> str:
    """由 action.metadata["deltas"] 构造本轮实际结算括号，如 `（军力 -3.0，士气 +1.0）`。

    硬性规则9要求 LLM 以"结尾括号内的数值变化"为实际结算结果——此前 key_events
    行只有 rationale 文本，规则不可执行，LLM 会把未结算的意图写成既成事实。
    无 deltas（或全为 0/内部标记）时返回空串，事件行不加括号。
    """
    if not isinstance(deltas, dict) or not deltas:
        return ""
    parts: list[str] = []
    for k, v in deltas.items():
        ks = str(k)
        if ks.startswith("_"):  # 内部标记（如 _intel_exposed），非真实指标
            continue
        try:
            fv = float(v)
        except (TypeError, ValueError):
            continue
        if abs(fv) < 1e-9:
            continue
        parts.append(f"{_metric_cn(ks)} {fv:+.1f}")
    return f"（{'，'.join(parts)}）" if parts else ""


def _outcome_marker(action: Any) -> str:
    """行动级过度声称标注（消费 metadata["outcome"]，simulator 行动构建时写入）。

    强结果断言但本轮无决定性指标变化的事件，行尾追加警示——报告 LLM
    （硬性规则9 语境）与人类读者都能看到哪些事件的叙事跑在了机制前面，
    不得把这类事件转写成既成事实。无标记/非过度声称返回空串。
    """
    meta = getattr(action, "metadata", None)
    if not isinstance(meta, dict):
        return ""
    outcome = meta.get("outcome")
    if isinstance(outcome, dict) and outcome.get("verdict") == "overclaim":
        return "（⚠叙事过度声称：本轮无决定性指标变化）"
    return ""


def _causal_dir_label(amt: float, metric: str, negative_metrics: set[str] | None) -> str:
    """因果方向标签（含量级）。

    修复（P1）：CAUSED 边存的是原始 delta，旧版仅按 amt>0 判"助益/削弱"，
    不看指标极性——负向指标（越高越坏，如 fatigue/polarization）的"极化度 +12"
    会被标成"助益"，把加害写成助益。现对负向指标翻转语义：
    delta>0 → 累积·削弱（恶化），delta<0 → 回落·助益（缓解）。
    """
    mag = "大幅" if abs(amt) >= 10 else ("中度" if abs(amt) >= 3 else "小幅")
    if abs(amt) < 1e-9:
        return f"持平({mag})"
    if metric in (negative_metrics or set()):
        return f"累积·削弱({mag})" if amt > 0 else f"回落·助益({mag})"
    return ("助益" if amt > 0 else "削弱") + f"({mag})"


def _looks_truncated(content: Any) -> bool:
    """启发式判断 LLM 输出是否疑似被 max_tokens 截断（JSON 不完整/括号未闭合）。

    解析失败的最主流因是截断——此时减半 max_tokens 只会截得更碎。调用方据此
    区分重试策略：疑似截断→保持预算并强化"紧凑完整"指令；否则才考虑减半。
    """
    s = content if isinstance(content, str) else str(content or "")
    s = s.strip()
    if not s:
        return True  # 空输出按截断/调用异常处理，保持预算重试
    return (s.count("{") > s.count("}")
            or s.count("[") > s.count("]")
            or s.count('"') % 2 == 1)


def _claims_victory(text: str) -> bool:
    """扫描文本是否出现"胜出断言"（客观裁决矛盾后置校验用）。

    保守处理：否定前缀（未能/没有/未…）命中的不算断言，避免"未能达成目标"误报。
    胜利关键词后接判据词（条件/指标/阈值…）视为引用判据而非断言——
    "无实体满足全部胜利条件"与裁决一致，不得误报（否定前缀仅回看 4 字，
    覆盖不到句首"无实体"这类远距离否定）。
    """
    if not text:
        return False
    for kw in _WIN_CLAIM_KW:
        for m in re.finditer(re.escape(kw), text):
            after = text[m.end():m.end() + 2]
            if any(after.startswith(s) for s in _WIN_CRITERIA_REF):
                continue  # 引用判据本身（"胜利条件/指标/阈值"），非胜出断言
            pre = text[max(0, m.start() - 4):m.start()]
            if not any(neg in pre for neg in _WIN_NEG_PREFIX):
                return True
    return False


def _load_rule_pack(domain: str) -> dict[str, Any]:
    """按域读取规则包（negative_metrics/initial_metrics/win_targets 的兜底来源）。

    generate_report 的 rule_engine 为可选参数（调用方未必传入）；未传入时从
    规则模板缓存直接读取。读取失败返回空 dict，调用方兜底空集合/保持现状。
    """
    if not domain:
        return {}
    try:
        from strategy_forge.core.rule_templates import get_template
        return get_template(domain) or {}
    except Exception:
        return {}


def _sample_arc_events(events: list[str], head_n: int = 5,
                       conflict_n: int = 15, tail_n: int = 15) -> list[str]:
    """全程弧线采样：开局锚点 + 高冲突事件 + 尾部近期事件。

    事件总数 <= (head+conflict+tail) 时全量返回；超长推演（50轮+）自动
    扩容比例——固定采样量在全本推演中会丢弃 95% 的事件，报告失去因果链。
    """
    # 超长推演：conflict_n 随事件量线性扩容（取总数 15%，保底 15）
    total = len(events)
    if total > 200:
        conflict_n = max(15, int(total * 0.15))
        tail_n = max(15, int(total * 0.10))
    if total <= head_n + conflict_n + tail_n:
        return events
    head = events[:head_n]
    tail = events[-tail_n:]
    middle = events[head_n:-tail_n]
    scored: list[tuple[int, int, str]] = []
    for idx, e in enumerate(middle):
        hits = sum(1 for kw in _CONFLICT_KW if kw in e)
        if hits > 0:
            scored.append((hits, idx, e))
    scored.sort(key=lambda x: (-x[0], x[1]))
    picked = sorted(scored[:conflict_n], key=lambda x: x[1])
    conflict = [e for _, _, e in picked]
    # 平缓事件采样通道：商业/科技推演缺少冲突关键词 → 补趋势型事件
    trend_scored: list[tuple[int, int, str]] = []
    for idx, e in enumerate(middle):
        hits = sum(1 for kw in _TREND_KW if kw in e)
        if hits > 0:
            trend_scored.append((hits, idx, e))
    trend_scored.sort(key=lambda x: (-x[0], x[1]))
    trend_picked = sorted(trend_scored[:max(3, conflict_n // 3)], key=lambda x: x[1])
    for _, _, e in trend_picked:
        if e not in conflict:
            conflict.append(e)
    # 量化模式（diplomatic_engagement/tech_investment 等）不含冲突关键词，
    # 冲突采样可能落空——兜底用均匀采样补齐到 conflict_n 条
    if len(conflict) < conflict_n and middle:
        step = max(1, len(middle) // conflict_n)
        extra = [middle[i] for i in range(0, len(middle), step)][:conflict_n - len(conflict)]
        conflict = sorted(conflict + extra, key=lambda e: events.index(e))
    seen: set[str] = set()
    out: list[str] = []
    for e in head + conflict + tail:
        if e not in seen:
            seen.add(e)
            out.append(e)

    # 语义去重：相邻事件内容相似度 >0.6 → 只保留第一条（消除"同一agent多轮重复同一动作"的流水账）
    if len(out) > 1:
        def _trigrams(s: str) -> set[str]:
            return {s[i:i+3] for i in range(len(s)-2)}
        deduped: list[str] = [out[0]]
        prev_set = _trigrams(out[0])
        for i in range(1, len(out)):
            curr = out[i]
            c_set = _trigrams(curr)
            union = len(prev_set | c_set)
            if union > 0:
                jaccard = len(prev_set & c_set) / union
                if jaccard > 0.6:
                    continue
            deduped.append(curr)
            prev_set = c_set
        out = deduped

    return out


def _ensure_min_events(sampled: list[str], source: list[str], min_n: int = 5) -> list[str]:
    """采样结果不足 min_n 条时，从 source 均匀补齐，保证报告最低锚点数。

    修复：此兜底原先在"统一弧线采样"处计算，但量化/叙事两分支都从头重算
    arc_events，兜底结果被覆盖、永不生效（死代码）。现下沉为按分支调用的
    工具函数，采样源与补齐源一致（叙事分支补齐源为 non_recall，避免混入
    已单独注入的语义召回事件）。
    """
    if len(sampled) >= min_n or len(source) < min_n:
        return sampled
    step = max(1, len(source) // min_n)
    fallback = [source[i] for i in range(0, len(source), step)][:min_n]
    return list(dict.fromkeys(sampled + fallback))


def _build_verdict_text(verdict: dict | None, simulation_mode: str = "game") -> str:
    """构建注入报告 prompt 的客观裁决文本（E6 裁决注入 + 阶段 3 模式分叉）。

    game 模式：裁决是胜负事实的唯一权威，附硬性一致规则（E6 原行为）。
    forecast 模式（描述性/预测型问题，goal_utils.is_descriptive_goal 判定）：
    裁决降级为量化参照——报告重心必须是回答核心问题（局势如何演变），
    不得写成胜负裁决书；达标/淘汰状态的引用仍须与裁决一致。
    纯函数，可单测（generate_report 内联构建的同逻辑提取）。
    """
    if verdict is None:
        return ("（本次报告未注入客观裁决；胜负表述须严格依据态势数据，"
                "不得虚构达标/胜出结论）")
    vlines: list[str] = []
    if simulation_mode == "forecast":
        vlines.append(
            "**模式提示**：本次推演是局势预测型问题——核心问题是局势如何演变，"
            "而非谁胜出。以下客观裁决仅作量化参照：报告的正文与结论必须聚焦回答"
            "核心问题（局势的演变脉络、关键驱动力、当前临界点、可能走向），"
            "不得把报告写成胜负裁决书。")
    vlines.append(f"- {verdict.get('summary', '')}")
    for e in verdict.get("entities", []):
        if e.get("success"):
            mark = "✔ 达标"
        elif not e.get("alive"):
            mark = "✘ 已淘汰"
        else:
            mark = "✘ 未达标"
        vlines.append(f"  - {e.get('name', '?')}: {mark}"
                      f"（win_score={e.get('win_score', 0):.2f}, cost={e.get('cost', 0):.2f}）")
    if simulation_mode == "forecast":
        vlines.append("**一致性规则**：正文引用达标/淘汰状态时须与上述裁决一致，"
                      "但表述重心是局势演变与驱动因素，而非胜负归属。")
    else:
        vlines.append("**硬性规则**：narrative 与 conclusion 的胜负表述必须与上述裁决一致——"
                      "裁决显示无实体达标时，严禁出现\"某方胜出/ victory 已定/达成最终目标\"等结论，"
                      "只能写\"相对优势与决定最终胜负的临界变量\"；裁决显示达标方时，不得将其写成败方。")
    return "\n".join(vlines)


def compute_objective_verdict(rule_engine: Any, states: dict[str, Any]) -> dict[str, Any] | None:
    """修复（E6）：用规则包结构化胜利条件对终局状态做客观裁决。

    judge() 此前唯一调用方是优化器（用于方案评分），主报告链路完全不接
    裁决——LLM 报告的"胜负结论"与客观阈值判定可能互相矛盾且无机制纠正。
    本函数对每个存活/终局实体跑 rule_engine.judge()，产出确定性裁决供
    报告 prompt 注入与 payload 落盘（叙事结论必须与之一致）。

    无规则引擎/无状态/无胜利条件时返回 None（叙事模式不裁决）。
    """
    if rule_engine is None or not states:
        return None
    win_target = getattr(rule_engine, "pack", {}).get("win_targets") or {}
    targets = win_target.get("metrics") or {}
    if not targets:
        return None  # 无结构化胜利条件 → 不做客观裁决（避免退化为全指标平均的误导结论）

    logic = win_target.get("threshold_logic", "all")
    entities: list[dict[str, Any]] = []
    for eid, st in states.items():
        try:
            j = rule_engine.judge(st, win_target)
        except Exception as e:
            logger.debug("[Reporter] judge(%s) 失败: %s", eid, e)
            continue
        entities.append({
            "entity_id": eid,
            "name": getattr(st, "name", "") or eid[:8],
            "success": bool(j.get("success")),
            "win_score": j.get("win_score", 0.0),
            "cost": j.get("cost", 0.0),
            "alive": bool(j.get("alive")),
        })
    if not entities:
        return None

    winners = [e["name"] for e in entities if e["success"]]
    # 修复（P2）：summary 分列"已淘汰方/未达标方"——旧版把已淘汰实体混入
    # "未达标方"，掩盖了"仍在局中但未达标"与"已被淘汰"的本质差异。
    eliminated = [e["name"] for e in entities if not e["success"] and not e["alive"]]
    not_met = [e["name"] for e in entities if not e["success"] and e["alive"]]
    losers = [e["name"] for e in entities if not e["success"]]  # 兼容旧键：含已淘汰
    thr_desc = "、".join(f"{m}≥{t}" for m, t in targets.items())
    # 修复（P2）：未知 logic 值旧版硬编码"加权得分≥0.5"失实——现如实标注
    # "自定义判定逻辑"（weighted_score 显式列出）。
    logic_desc = {"all": "全部满足", "any": "任一满足",
                  "weighted_score": "加权得分≥0.5"}.get(logic, f"自定义判定逻辑（{logic}）")
    # 修复：旧版 header 以"："结尾又与正文用"；"join → "）：；无实体达标"悬空
    # 分号。现 header 单独前置，正文分号连接。
    header = f"客观裁决（胜利条件：{thr_desc}，{logic_desc}）："
    summary_parts = [f"达标方：{'、'.join(winners)}" if winners else "无实体达标"]
    if eliminated:
        summary_parts.append(f"已淘汰方：{'、'.join(eliminated)}")
    if not_met:
        summary_parts.append(f"未达标方：{'、'.join(not_met)}")
    # P1a：win_score 语义澄清——它是"各胜利指标相对阈值的平均逼近度"连续分，
    # 与"达标"硬门槛是两回事（实测 win_score=0.987 仍判未达标，二者并排
    # 展示极易被误读为"接近获胜"）。随裁决落盘供报告/前端明示。
    score_note = (
        "win_score 为各胜利指标相对阈值的平均逼近度（0-1 连续分，封顶 1.0），"
        "仅反映达标程度、不是胜负判据；达标须满足上述胜利条件且未被淘汰，"
        "win_score 高≠获胜"
    )
    return {
        "logic": logic,
        "logic_desc": logic_desc,
        "targets": targets,
        "threshold_desc": thr_desc,
        "winners": winners,
        "losers": losers,
        "eliminated": eliminated,
        "not_met": not_met,
        "entities": entities,
        "score_note": score_note,
        "summary": header + "；".join(summary_parts),
    }


def _level_label(v: float) -> str:
    """将指标值映射为定性档位（不输出具体数值，避免过度戏剧化极端值）。"""
    if v >= 70:
        return "高位"
    if v >= 45:
        return "中位"
    if v >= 20:
        return "偏低"
    return "低位承压"


def _trend_label(d: float) -> str:
    """将累计变化量映射为趋势词。"""
    if d > 15:
        return "显著上升"
    if d > 3:
        return "上升"
    if d < -15:
        return "显著下降"
    if d < -3:
        return "下降"
    return "趋稳"


def _build_quantified_summary(
    rounds: list[SimulationRound],
    states: dict[str, Any] | None,
    thresholds: dict[str, float] | None = None,
    win_metrics: set[str] | None = None,
    initial_metrics: dict[str, float] | None = None,
) -> str:
    """Build a structured qualitative trajectory summary for the report prompt.

    每个实体输出其关键指标的快照：档位·趋势·累计变化·淘汰线参考。
    数值仅注入 prompt 供 LLM 理解方向性——LLM 仍以叙事输出趋势，不复制数字。

    win_metrics: 胜利条件指标集合——必须与"逼近淘汰线指标"一起注入，否则
      win_targets 指标健康时完全不出现，LLM 拿不到裁决相关数值。
    initial_metrics: 规则包初值——history 截断（500 条上限）时"首值"失真的修正源。
    """
    if not states:
        return "（叙事模式，无量化指标数据）"

    _mn = _metric_cn
    thresholds = thresholds or {}
    initial_metrics = initial_metrics or {}

    parts: list[str] = []
    for eid, st in states.items():
        name = getattr(st, "name", eid[:8])
        metrics = getattr(st, "metrics", {})
        if not metrics:
            parts.append(f"{name}: 无指标")
            continue
        history = getattr(st, "history", []) or []
        deltas_by_metric: dict[str, float] = {}
        first_by_metric: dict[str, float] = {}
        min_by_metric: dict[str, float] = {}
        for h in history:
            m = h.get("metric", "")
            d = h.get("delta", 0)
            if not m:
                continue
            deltas_by_metric[m] = deltas_by_metric.get(m, 0) + float(d)
            nv = float(h.get("new", h.get("old", 0)))
            if m not in first_by_metric:
                first_by_metric[m] = float(h.get("old", nv))
            min_by_metric[m] = min(min_by_metric.get(m, nv), nv)

        # 选取关键指标（修复）：逼近淘汰线指标 ∪ 胜利条件指标（去重，上限8）——
        # 旧版仅按逼近度取前5，win_targets 指标健康时完全不出现，LLM 拿不到
        # 裁决相关数值；现先收逼近淘汰线的，再收胜利条件的，最后按逼近度补齐。
        scored = []
        for k, v in metrics.items():
            th = thresholds.get(k, 0)
            proximity = float(v) / max(float(th), 1.0) if th > 0 else 10.0
            scored.append((proximity, k, v, th))
        scored.sort()
        wm = win_metrics or set()
        selected: list[tuple[float, str, float, float]] = []
        _seen: set[str] = set()
        for proximity, k, v, th in scored:  # 1) 逼近淘汰线
            if th > 0 and v <= th * 1.3 and k not in _seen:
                selected.append((proximity, k, v, th))
                _seen.add(k)
        for proximity, k, v, th in scored:  # 2) 胜利条件指标（裁决相关，必须出现）
            if k in wm and k not in _seen:
                selected.append((proximity, k, v, th))
                _seen.add(k)
        for proximity, k, v, th in scored:  # 3) 按逼近度补齐到上限
            if len(selected) >= _QUANT_METRIC_CAP:
                break
            if k not in _seen:
                selected.append((proximity, k, v, th))
                _seen.add(k)

        segs: list[str] = []
        for _, k, v, th in selected:
            label = _mn(k)
            level = _level_label(v)
            trend = _trend_label(deltas_by_metric.get(k, 0.0))
            cum_delta = deltas_by_metric.get(k, 0.0)
            th_text = f" 淘汰线={th:.0f}" if th > 0 else ""
            near_thresh = " ⚠逼近淘汰线" if th > 0 and v <= th * 1.3 else ""
            # 区分战略性投入（现金流下降但研发/市占上升）与危机型下跌
            qualifier = ""
            if k in ("cash_flow", "supply") and cum_delta < -3:
                rnd_d = deltas_by_metric.get("rnd", 0)
                ms_d = deltas_by_metric.get("market_share", 0)
                if rnd_d > 3 or ms_d > 3:
                    qualifier = "（战略性投入，非危机）"
            # 指标时序：首值→末值（最低值），供 LLM 判断真实走势，避免"指标归零仍称占据主动"。
            # 首值优先取规则包 initial_metrics——history 有 500 条截断上限
            # （EntityState.apply_delta），超长推演下首条 old 并非真开局值；
            # 规则包不可达时回退 history 首条 old（现状）。
            timeline = ""
            if initial_metrics and k in initial_metrics:
                fv = float(initial_metrics[k])
                mn = min(min_by_metric.get(k, v), fv)
                timeline = f" 首{fv:.0f}→末{v:.0f}(最低{mn:.0f})"
            elif k in first_by_metric:
                fv = first_by_metric[k]
                mn = min_by_metric.get(k, v)
                timeline = f" 首{fv:.0f}→末{v:.0f}(最低{mn:.0f})"
            segs.append(f"{label}({level}·{trend} Δ{cum_delta:+.0f}{th_text}{near_thresh}{qualifier}{timeline})")

        parts.append(f"{name}: {'; '.join(segs) if segs else '无关键指标'}")
    return "\n".join(parts)


async def generate_report(
    session: DeductionSession,
    graph: DeductionGraphStore,
    rounds: list[SimulationRound],
    log_fn: Callable[[str, str], None],
    preprocessor: Any = None,
    pre_goals: list[str] | None = None,
    states: dict[str, Any] | None = None,
    thresholds: dict[str, float] | None = None,
    goal_resolution: str = "",
    personality_log: list[dict[str, Any]] | None = None,
    entity_registry: Any = None,
    verdict: dict[str, Any] | None = None,
    rule_engine: Any = None,
    simulation_mode: str = "game",
) -> DeductionReport:
    from strategy_forge.core.config import config
    from strategy_forge.core.llm_client import DeductionLLMClient as LLMClient
    from strategy_forge.core.llm_client import Message
    from strategy_forge.core.providers import registry as _reg

    # Collect key events from all rounds (not just last 5)
    key_events: list[str] = []
    agent_trajectories: dict[str, list[str]] = {}
    # Track per-round deltas for turning point detection
    all_deltas: list[tuple[int, str, str, float]] = []  # (round, agent, metric, delta)

    # 修复（P1）：叙事模式 states 为空时，_agent_name 旧版回退 aid[:8]（uuid 片段），
    # prompt 证据序列变成 "[轮3] 4f2a9c1e: post — …"，LLM 无法把行动归属到人物。
    # 现先从图谱 Agent 节点建 id→name 映射兜底（graph 可能为 None/查询失败，
    # 均兜底截断 ID）。
    _agent_names: dict[str, str] = {}
    if graph is not None:
        try:
            _arows = graph.query(f"MATCH (a:{graph.AGENT_TABLE}) RETURN a.id, a.name") or []
            for r in _arows:
                if r and r[0]:
                    _agent_names[str(r[0])] = str(r[1]) if r[1] else str(r[0])[:8]
        except Exception as e:
            logger.debug("[Reporter] Agent id→name 映射查询失败: %s", e)

    def _agent_name(aid: str) -> str:
        if states and aid in states:
            nm = getattr(states[aid], "name", "")
            if nm:
                return nm
        if aid in _agent_names:
            return _agent_names[aid]
        return aid[:8]

    # 修复（P1/P2）：指标极性与初值解析——因果归因/转折措辞/量化摘要"首值"都要用。
    # rule_engine 为可选参数（调用方当前未传入）；未传入时按域从规则包直接读取，
    # 两者均不可得时兜底空集合（保持现状行为）。
    _pack: dict[str, Any] = {}
    if rule_engine is not None:
        _pack = getattr(rule_engine, "pack", None) or {}
    negative_metrics: set[str] = set(_pack.get("negative_metrics") or [])
    _domain = ""
    if states:
        try:
            _domain = getattr(next(iter(states.values())), "domain", "") or ""
        except (StopIteration, AttributeError):
            _domain = ""
    if not _pack and _domain:
        _pack = _load_rule_pack(_domain)
        negative_metrics = set(_pack.get("negative_metrics") or [])
    initial_metrics: dict[str, float] = {}
    for _k, _v in (_pack.get("initial_metrics") or {}).items():
        try:
            initial_metrics[str(_k)] = float(_v)
        except (TypeError, ValueError):
            continue

    for rnd in rounds:
        for action in rnd.actions:
            brief = action.content[:60].split("，")[0]
            # 修复（P1）：拼接本轮实际结算括号（action.metadata["deltas"]，指标名中文化）
            # ——硬性规则9要求以"结尾括号内数值变化"为实际结算，旧版行内只有
            # rationale 文本，规则不可执行；无 deltas 的行动不加括号。
            _meta = getattr(action, "metadata", None)
            _deltas = _meta.get("deltas") if isinstance(_meta, dict) else None
            key_events.append(
                f"[轮{rnd.round_number}] {_agent_name(action.agent_id)}: "
                f"{action.action_type} — {brief}{_settlement_suffix(_deltas)}"
                f"{_outcome_marker(action)}")
            agent_trajectories.setdefault(action.agent_id, []).append(action.content[:60])
            if hasattr(action, "metadata") and isinstance(action.metadata, dict):
                for m, v in action.metadata.get("deltas", {}).items():
                    if abs(float(v)) > 3:
                        # 修复（P2）：转折事件用真名（旧版 aid[:8] 不透明）
                        all_deltas.append((rnd.round_number, _agent_name(action.agent_id), m, float(v)))

    # 跨轮语义召回：从向量库 events 表按场景主题召回最相关事件，补足"只看最近5轮"的盲区
    if preprocessor is not None:
        try:
            query = (session.title or session.source_material[:200] or "关键转折与冲突").strip()
            recalled = preprocessor.retrieve_dynamic_events(query, max(_reg.retrieve_top_k, 10),
                min_similarity=_reg.similarity_threshold)
            for c in recalled:
                line = f"[语义召回] {c[:100]}"
                if line not in key_events:
                    key_events.append(line)
            if recalled:
                log_fn("report", f"向量库语义召回 {len(recalled)} 条跨轮关键事件")
        except Exception as e:
            logger.debug("[Reporter] 语义召回关键事件失败: %s", e)

    if not key_events:
        return DeductionReport(
            session_id=session.id,
            summary="推演未产生足够事件数据以生成报告。",
            raw_graph_stats={"entities": session.entity_count, "relations": session.relation_count},
        )

    # 从知识图谱取关键关系(按权重)丰富报告
    key_relations = "（无显著关系）"
    if graph is not None:
        try:
            rows = graph.query(
                "MATCH (a:Entity)-[r:RELATES]->(b:Entity) "
                "RETURN a.name, r.relation, b.name, r.weight "
                "ORDER BY r.weight DESC LIMIT 15"
            )
            rels = [f"- {r[0]} --[{r[1]}]--> {r[2]}"
                    for r in rows if r and r[0] and r[2]]
            if rels:
                key_relations = "\n".join(rels)
                log_fn("report", f"图谱关键关系 {len(rels)} 条注入报告")
        except Exception as e:
            logger.debug("[Reporter] 关系查询失败: %s", e)

    # 从 Kuzu 时序行动图(Agent-[ACTED]->Event)取全局事件序列，供因果链分析
    action_timeline = "（无行动时序记录）"
    if graph is not None:
        try:
            seq = graph.get_event_sequence(limit=30)
            lines = [f"- [{e['timestamp'][:19]}] {e['agent_name']} {e['action']}: {e['description'][:60]}"
                     for e in seq if e.get("agent_name")]
            if lines:
                action_timeline = "\n".join(lines)
                log_fn("report", f"Kuzu 行动时序 {len(lines)} 条注入报告")
        except Exception as e:
            logger.debug("[Reporter] 行动时序查询失败: %s", e)

    # 确定性因果归因：从 Kuzu CAUSED 边汇总"源→目标 影响方向"，并附加轮次和变化量级
    causal_attribution = "（无确定性因果数据）"
    # 修复（P2）：同一份图谱因果数据确定性落入返回结构的 causal_summary 键——
    # 旧版该键依赖 LLM 输出（report_data.get），但 prompt/schema 从不要求，
    # 前端消费恒为空（死链路）。
    causal_summary_lines: list[str] = []
    if graph is not None:
        try:
            summary = graph.get_causal_summary(limit=15)
            clines = []
            for s in summary:
                if not s.get("metric"):
                    continue
                amt = float(s["amount"])
                m_cn = _metric_cn(s["metric"])
                direction = _causal_dir_label(amt, s["metric"], negative_metrics)
                clines.append(f"- {s['source']} → {s['target']}: {m_cn} {direction}"
                              f"（{amt:+.0f}）")
                causal_summary_lines.append(
                    f"{s['source']} → {s['target']}: {m_cn} {amt:+.0f} → {direction}")
            if clines:
                causal_attribution = "\n".join(clines)
                log_fn("report", f"Kuzu 确定性因果归因 {len(clines)} 条注入报告")
        except Exception as e:
            logger.debug("[Reporter] 因果归因查询失败: %s", e)

    # ── 重点转折事件：方向性变化最大的 3 个事件 ──
    turning_points = "（无显著转折事件）"
    if all_deltas:
        top_3 = sorted(all_deltas, key=lambda x: abs(x[3]), reverse=True)[:3]
        tp_lines = []
        for r, agent, metric, delta in top_3:
            # 修复（P2）：行为体真名（all_deltas 构造处已改用 _agent_name）+
            # 指标中文名（与 quantified_context 口径一致）；负向指标用
            # "恶化/缓解"措辞（旧版"激增"会把 fatigue 上涨误读为好事）。
            if metric in negative_metrics:
                word = "恶化（累积）" if delta > 0 else "缓解（回落）"
            else:
                word = "激增" if delta > 0 else "骤降"
            tp_lines.append(f"- [R{r}] {agent} → {_metric_cn(metric)}: {word}{abs(delta):.0f}")
        if tp_lines:
            turning_points = "\n".join(tp_lines)

    # 推演设定上下文
    domain_text = "叙事模式（无量化）"
    if states:
        try:
            first = next(iter(states.values()))
            d = getattr(first, "domain", "")
            if d and d != "generic":
                domain_text = d
        except (StopIteration, AttributeError):
            pass
    agent_overview = "（无智能体数据）"
    # 修复（P2）：注册中心分支与图谱分支旧版互相覆盖——图谱查询成功即无条件
    # 覆盖注册中心统计（freq/保留理由丢失），注册中心未传参时分支形同虚设。
    # 现改为合并：注册中心信息（频次/保留理由）为主，图谱人格为辅——同名条目
    # 追加人格摘要，图谱独有条目补入。
    _ov_lines: dict[str, str] = {}
    _ov_order: list[str] = []
    if entity_registry is not None:
        kept = entity_registry.get_kept()
        for e in kept[:30]:
            _ov_lines[e.name] = f"- {e.name} [{e.type}, freq={e.freq}] → {e.reason}"
            _ov_order.append(e.name)
        log_fn("report", f"注册中心 {entity_registry.kept}/{entity_registry.total} 实体注入报告概览")
    if graph is not None:
        try:
            agents = graph.query(
                f"MATCH (a:{graph.AGENT_TABLE}) RETURN a.name, a.persona ORDER BY a.name")
            if agents:
                # 智能体概览上限随总数自适应：长篇推演 50+ 智能体时扩容
                agent_limit = min(len(agents), max(12, session.agent_count // 2))
                for r in agents[:agent_limit]:
                    if not r or not r[0]:
                        continue
                    persona = (r[1] or "")[:60]
                    if r[0] in _ov_lines:
                        # 注册中心已有：图谱人格作补充，不覆盖主信息
                        if persona:
                            _ov_lines[r[0]] += f"｜画像: {persona}"
                        continue
                    if len(_ov_order) >= 40:  # 合并总量上限，防 prompt 膨胀
                        continue
                    _ov_lines[r[0]] = f"- {r[0]}: {persona}" if persona else f"- {r[0]}"
                    _ov_order.append(r[0])
        except Exception:
            pass
    if _ov_order:
        agent_overview = "\n".join(_ov_lines[n] for n in _ov_order)
        log_fn("report", f"智能体总览（注册中心+图谱合并）{len(_ov_order)} 个注入报告")

    client = LLMClient()
    _thresholds: dict[str, float] = thresholds or {}
    # 修复（P2）：胜利条件指标（verdict.targets ∪ 规则包 win_targets）必须随
    # 量化摘要注入——旧版只展示"最逼近淘汰线"前5指标，win_targets 指标健康时
    # 完全不出现，LLM 拿不到裁决相关数值。"首值"优先取规则包 initial_metrics
    # （history 有 500 条截断，首条 old 失真）。
    _win_metrics = set(((verdict or {}).get("targets") or {}).keys())
    _win_metrics |= set(((_pack.get("win_targets") or {}).get("metrics") or {}).keys())
    quantified_context = _build_quantified_summary(
        rounds, states, _thresholds,
        win_metrics=_win_metrics, initial_metrics=initial_metrics)
    immutable_goals = "；".join(pre_goals) if pre_goals else "（无）"
    if goal_resolution:
        immutable_goals += f"（收敛判定：{goal_resolution}）"

    is_narrative = states is None or len(states) == 0
    # 修复（P2）：量化配置已注入（rule_engine/thresholds）但 states 为空时，
    # 旧版静默降级为故事叙事模式，用户误以为在看量化报告。现 log warning
    # 并在报告 summary 开头明示降级（见 return 处 summary 前缀）。
    _quant_config_present = rule_engine is not None or thresholds is not None
    _quant_anomaly = _quant_config_present and is_narrative
    if _quant_anomaly:
        logger.warning("[Reporter] 量化配置存在但 states 为空，报告降级为叙事模式")
        log_fn("report", "⚠ 量化数据缺失：已注入量化配置但无实体状态，报告降级为叙事模式")
    if is_narrative:
        # 叙事模式：新闻稿式实事求是纪实，低温求稳求真
        agent_count = session.agent_count
        output_len = max(2000, min(30000, agent_count * 300 + len(key_events) * 80))
        # 语义召回事件单独注入，帮助 LLM 识别跨轮关键情节
        recall_events = [e for e in key_events if "[语义召回]" in e]
        non_recall = [e for e in key_events if "[语义召回]" not in e]
        narrative_goals = ("；".join(pre_goals) if pre_goals
                           else "（用户未指定核心问题——结局需明确交代各主要角色的最终结局与格局归属，不得含糊收尾）")
        if goal_resolution:
            narrative_goals += f"\n推演中期裁判已判定收敛结果（结局必须与之一致）：{goal_resolution}"
        arc_events = _ensure_min_events(_sample_arc_events(non_recall), non_recall)
        evolution_lines: list[str] = []
        for p in (personality_log or [])[-30:]:
            old = p.get("old_extra") or "（初始人格）"
            evolution_lines.append(
                f"- [R{p.get('round', '?')}] {p.get('agent', '?')}: {old} → {p.get('new_extra', '')}")
        personality_evolution = "\n".join(evolution_lines) if evolution_lines else "（无人格演变记录）"
        prompt_str = Template(_REPORT_PROMPT_NARRATIVE).substitute(
            output_length=str(output_len),
            immutable_goals=narrative_goals,
            agent_overview=agent_overview,
            personality_evolution=personality_evolution,
            key_events="\n".join(arc_events),
            action_timeline=action_timeline,
            key_recall="\n".join(recall_events) if recall_events else "（无）",
        )
        log_fn("report", f"叙事收束事件采样: 全程{len(non_recall)}条 → 弧线采样{len(arc_events)}条"
                          f" | 人格演变 {len(evolution_lines)} 条注入")
        system = "你是实事求是的新闻作者，以新闻稿体撰写推演纪实。只输出 JSON。"
        report_temp = 0.3
    else:
        # 量化模式也使用弧线采样（与叙事模式一致），避免报告只引用尾轮事件
        arc_events = _ensure_min_events(_sample_arc_events(key_events), key_events)
        numbered = [f"[事件{i+1}] {e}" for i, e in enumerate(arc_events)]
        # 修复（E6）：客观裁决注入——胜负事实以规则引擎确定性判定为唯一权威，
        # 叙事结论不得与之矛盾（杜绝"报告称A胜出、阈值判定A未达标"的无机制冲突）
        # 阶段 3：forecast 模式（描述性问题）下裁决降级为量化参照，
        # 报告重心转回核心问题本身（_build_verdict_text 纯函数承载分叉）。
        verdict_text = _build_verdict_text(verdict, simulation_mode)
        prompt_str = Template(_REPORT_PROMPT).substitute(
            title=session.title or "推演会话",
            domain=domain_text,
            immutable_goals=immutable_goals,
            agent_count=session.agent_count,
            round_count=session.current_round,
            agent_overview=agent_overview,
            key_relations=key_relations,
            key_events="\n".join(numbered),
            action_timeline=action_timeline,
            quantified_context=quantified_context,
            objective_verdict=verdict_text,
            causal_attribution=causal_attribution,
            turning_points=turning_points,
        )
        system = "你是推演分析专家，撰写自然语言推演报告。只输出 JSON。"
        report_temp = 0.4

    messages = [Message(role="user", content=prompt_str)]

    # ── 中文感知 Token 估算 + 上下文窗口安全上限 ──
    _cn = len(re.findall(r"[\u4e00-\u9fff]", prompt_str))
    _input_est = _cn + max(1, (len(prompt_str) - _cn) // 3)
    _ctx_limit = int(os.getenv("FORGE_CTX_LIMIT", "262144"))
    _safe_max = max(2000, _ctx_limit - _input_est - 200)
    report_max_tokens = min(config.deduction_report_max_tokens, _safe_max)
    log_fn("report", f"Token估算: input≈{_input_est} max_tokens={report_max_tokens}")

    default_report = DeductionReport(
        session_id=session.id,
        summary="推演完成，但报告生成失败——请查看事件时间线获取详细信息。",
        key_events=[{"description": e} for e in arc_events],
        agent_trajectories=agent_trajectories,
        raw_graph_stats={"entities": session.entity_count, "relations": session.relation_count},
    )

    # ── 报告生成：统一用 json_schema + 指数退避重试 ──
    # 修复（P1）：旧版解析失败一律 max_tokens 减半——解析失败最主流因是输出被
    # max_tokens 截断，减半预算只会截得更碎，三连败落"报告生成失败"占位。
    # 现按失败模式区分：疑似截断（括号未闭合/JSON 不完整）→ 保持预算并追加
    # "紧凑完整"强化指令；仅输出明显发散（括号闭合仍解析失败）时才减半。
    # 修复（E2E 报告三连败）：调用级失败（模型输出非法 JSON）此前归入"发散"
    # 分支——减半预算同参重试。但解析错误位置远在输出末尾之前（实测 char
    # 367/15000），减半毫无意义还制造真截断风险；同参重试几乎必然复现同型
    # 非法格式（本地模型偶发未转义换行）。现追加 _FORMAT_HINT 纠正指令并
    # 保持预算；会话日志同时带错误详情（旧版只记类型名，UI 无法定位原因）。
    report_data: dict[str, Any] = {}
    max_retries = 3
    last_error: str = ""
    # 失败模式："truncated"=疑似截断 / "format"=调用级非法 JSON / "parse"=其他解析失败
    _last_fail_mode = ""
    for attempt in range(1, max_retries + 1):
        _current_max = (report_max_tokens
                        if (attempt == 1 or _last_fail_mode in ("truncated", "format"))
                        else max(1500, report_max_tokens // 2))
        _msgs = messages
        if attempt > 1 and _last_fail_mode == "truncated":
            _msgs = [Message(role="user", content=prompt_str + _TRUNCATION_HINT)]
        elif attempt > 1 and _last_fail_mode == "format":
            _msgs = [Message(role="user", content=prompt_str + _FORMAT_HINT)]
        try:
            response = await client.chat_json(
                _msgs, system=system,
                schema_name="report_quantified",
                temperature=report_temp, max_tokens=_current_max)
            content = extract_text(response)
            report_data = _parse_report_json(content)
            # 修复（P2）：dict 非空但缺 narrative 键（两种 schema 均要求）也视为
            # 解析失败进重试——旧版放行后 summary 落"报告生成失败"占位与风险
            # 区块并存，自相矛盾。
            if isinstance(report_data, dict) and report_data.get("narrative"):
                break  # 解析成功且含正文
            _last_fail_mode = "truncated" if _looks_truncated(content) else "parse"
            raw_preview = (content or "")[:200].replace("\n", "\\n")
            last_error = (f"parse_fail(attempt={attempt}, truncated={_last_fail_mode == 'truncated'}, "
                          f"preview='{raw_preview}')")
            log_fn("report", f"报告 JSON 解析失败(第{attempt}次, 疑似截断={_last_fail_mode == 'truncated'})，"
                             f"{'保持预算并强化紧凑完整指令' if _last_fail_mode == 'truncated' else '降 max_tokens'}重试")
        except Exception as e:
            last_error = f"llm_fail(attempt={attempt}, err={e})"
            # 修复：会话日志必须带错误详情——旧版只记类型名（"LLMResponseError"），
            # UI 日志无法定位失败原因（详情只进后端日志，用户侧不可见）
            log_fn("report", f"报告 LLM 调用失败(第{attempt}次)：{type(e).__name__}: {str(e)[:200]}")
            # 调用级失败：非法 JSON 输出（llm_client 错误信息含 "valid JSON" 及
            # 解析位置/预算）→ 格式纠正指令重试；连接类错误保持旧减半策略
            _last_fail_mode = "format" if "valid JSON" in str(e) else "parse"
            if attempt < max_retries:
                import asyncio
                await asyncio.sleep(1.0 * attempt)

    # 修复（P2）：守卫同步收紧——三次尝试后 report_data 仍缺 narrative（解析出
    # 非空 dict 但无正文键）也按失败处理，杜绝"部分区块 + 失败占位"并存。
    if not report_data or not report_data.get("narrative"):
        logger.warning("[Deduction] 报告生成全部重试失败: %s", last_error)
        log_fn("report", f"报告生成失败(已重试{max_retries}次)，使用默认摘要")
        return default_report

    log_fn("report", "报告 LLM 生成完成")

    # 归一化：模型可能返回 dict 列表而非 | 分隔字符串，统一转换避免前端崩溃
    raw_risks = report_data.get("risk_alerts", [])
    normalized_risks: list[str] = []
    for item in raw_risks:
        if isinstance(item, str):
            if item.strip():
                normalized_risks.append(item.strip())
        elif isinstance(item, dict):
            title = str(item.get("风险标题") or item.get("risk_title") or item.get("标题", "") or "").strip()
            path = str(item.get("具体触发机制/路径") or item.get("trigger_path") or item.get("触发路径", "") or "").strip()
            target = str(item.get("受影响方") or item.get("affected_entity") or item.get("受方", "") or "").strip()
            # 修复（P2）：全字段为空的条目过滤——旧版产出 " |  | " 空管道串
            if not (title or path or target):
                continue
            normalized_risks.append(f"{title} | {path} | {target}")
        else:
            s = str(item).strip()
            if s:
                normalized_risks.append(s)

    raw_recs = report_data.get("recommendations", [])
    normalized_recs: list[str] = []
    for item in raw_recs:
        if isinstance(item, str):
            normalized_recs.append(item)
        elif isinstance(item, dict):
            agent = item.get("针对方") or item.get("agent") or ""
            action = item.get("具体动作") or item.get("action") or ""
            effect = item.get("预期机制与效果") or item.get("effect") or ""
            normalized_recs.append(f"{agent}→{action}→{effect}")
        else:
            normalized_recs.append(str(item))

    # 归一化：确保 summary/conclusion 始终为字符串
    narrative_raw = report_data.get("narrative", "") or report_data.get("summary", default_report.summary)
    conclusion_raw = report_data.get("conclusion", "")
    narrative = str(narrative_raw) if not isinstance(narrative_raw, str) else narrative_raw
    conclusion = str(conclusion_raw) if not isinstance(conclusion_raw, str) else conclusion_raw

    # 修复（P1）：客观裁决与叙事矛盾的轻量后置校验——payload 已带 verdict（E6），
    # 但 LLM 违反硬性规则（裁决"无实体达标"却写"X胜出"）时无任何检测。现扫描
    # narrative/conclusion 的胜出断言关键词，命中则在报告末尾追加一行标注
    # （只标注不改写，保守处理）。verdict 有胜者但叙事未提及的情况不标注，
    # 避免过度干预。
    if verdict and not verdict.get("winners") and _claims_victory(narrative + "\n" + conclusion):
        narrative += ("\n\n⚠ 注意：客观裁决显示无实体达标，以上叙事结论与裁决不一致，"
                      "请以裁决为准。")
        log_fn("report", "检测到叙事胜出断言与客观裁决矛盾，已追加一致性标注")

    return DeductionReport(
        session_id=session.id,
        # 修复（P2）：量化配置异常降级时明示（与上方 _quant_anomaly 检测对应）
        summary=("（量化数据缺失，以下为叙事模式报告）" + narrative) if _quant_anomaly else narrative,
        key_events=[{"description": e} for e in arc_events],
        agent_trajectories=default_report.agent_trajectories,
        risk_alerts=normalized_risks,
        recommendations=normalized_recs,
        # 修复（P2）：causal_summary 由图谱 CAUSED 边确定性生成（含负向指标
        # 极性修正），不再依赖 LLM 输出（prompt/schema 从不要求 → 恒空死链路）
        causal_summary=causal_summary_lines,
        stage_narratives=report_data.get("stage_narratives", []) or report_data.get("character_arcs", []),
        # deviation_analysis 死链路已整体移除（字段/payload 键/前端区块；
        # prompt/schema 从不要求 → 恒空，质量审查 P2）
        conclusion=conclusion,
        raw_graph_stats={"entities": session.entity_count, "relations": session.relation_count},
    )


def _parse_report_json(raw: str) -> dict[str, Any]:
    import logging

    from ._utils import extract_json
    data = extract_json(raw)
    if data is None:
        logger = logging.getLogger(__name__)
        logger.warning("[Reporter] extract_json 返回 None, raw[:200]=%s", (raw or "")[:200])
        return {}
    if not isinstance(data, dict):
        logger = logging.getLogger(__name__)
        logger.warning("[Reporter] extract_json 返回非 dict: %s, raw[:200]=%s",
                       type(data).__name__, (raw or "")[:200])
        return {}
    return data
