"""Strategic Reasoner — multi-candidate generation + heuristic scoring + trust matrix.

Provides deep strategic reasoning for simulation agents, replacing inline prompt assembly.
Supports user intervention awareness via vector-store priority events.
"""
from __future__ import annotations

import asyncio
import heapq
import json
import logging
import re
from collections import defaultdict
from string import Template
from typing import Any

from ._utils import extract_text
from .models import DeductionAgentProfile
from .preprocessor import DeductionPreprocessor

logger = logging.getLogger(__name__)

# 情感关键词：推演事件内容以中文为主，旧版仅英文关键词 → 信任矩阵
# 永远无法从交互内容更新（record_interaction 的情感检测形同虚设）。
_POSITIVE_KW = frozenset({
    "support", "help", "cooperate", "praise", "agree",
    "支持", "帮助", "合作", "赞扬", "赞同", "援助", "声援", "结盟", "友好", "感谢信",
})
_NEGATIVE_KW = frozenset({
    "oppose", "attack", "betray", "insult", "threaten", "block",
    "反对", "攻击", "背叛", "侮辱", "威胁", "封锁", "宣战", "制裁", "谴责", "断交",
})


# 关键词停用词：功能词/情态动词几乎出现在所有候选里，无区分度——若干预关键词
# 被功能词占满，加分就失去引导意义。仅过滤明确的功能词，宁多勿漏。
_KW_STOPWORDS = frozenset({
    # 中文功能词
    "必须", "应当", "应该", "需要", "可以", "能够", "可能", "进行", "予以", "给予",
    "确保", "切实", "认真", "积极", "大力", "全面", "深入", "抓紧", "尽快", "立即",
    "有关", "相关", "各项", "一定", "特别", "尤其", "以及", "并且", "但是", "如果",
    "工作", "问题", "情况", "方面", "要求", "原则", "重要", "主要", "加强", "推进",
    # 英文功能词
    "the", "and", "for", "with", "that", "this", "from", "have", "has", "had",
    "are", "was", "were", "not", "but", "all", "any", "can", "will", "you",
    "your", "their", "its",
})


def _match_keywords(text: str, top_k: int = 20) -> list[str]:
    """提取 ≥2 字关键词（小写），用于干预/目标对齐的中文关键词匹配。

    旧版 `text[:40].split()` 对中文（无空格）只产出单个长串，`kw in content`
    命中趋零 → 干预引导加分实际失效，启发式重排只由 risk_level 主导。
    现统一走项目分词模块（jieba cut_for_search）：子词粒度（粮食安全→粮食/安全）
    对子串匹配召回更高；过滤功能词停用词；分词不可用时回退正则。
    """
    if not text or not text.strip():
        return []
    try:
        from strategy_forge.core.tokenizer import tokenize_words
        words = tokenize_words(text)
    except Exception:  # 分词模块不可用时兜底
        words = set()
    kws = [w for w in words if w and w not in _KW_STOPWORDS]
    if not kws:
        # 兜底：CJK 连续字块 + 英文词
        kws = re.findall(r"[\u4e00-\u9fff]{2,6}|[A-Za-z]{3,}", text)
    seen: set[str] = set()
    out: list[str] = []
    for k in sorted(kws, key=len, reverse=True):
        kl = str(k).strip().lower()
        if len(kl) >= 2 and kl not in seen and kl not in _KW_STOPWORDS:
            seen.add(kl)
            out.append(kl)
    return out[:top_k]


_CANDIDATE_PROMPT = """你是一个战略顾问。为 $agent_name 生成 $candidate_count 个不同的行动策略。

## 不可变目标（最高优先级，贯穿整个模拟）
$immutable_goals

## 外部指令（最高优先级，必须影响每个候选）
$user_intervention

## 智能体档案
人格: $persona
背景: $background
目标: $goals

## 你最近几轮已执行的行动（本轮禁止生成与这些雷同的行动——必须推进新的实质性进展，如升级冲突、兑现承诺、改变结盟、迫使摊牌）
$recent_own_actions

## 当前世界状态
轮次: $round_number
近期事件: $recent_events

## 信任关系摘要
$trust_summary

## 关系网络（来自知识图谱：盟友 / 对手）
$relationship_context

## 语义记忆召回（与「你」相关的原著/材料片段——可参考其事实与立场，不要照抄原文）
$static_knowledge

## 历史记忆（本次推演经历、各方互动与你对他们的认知）
$dynamic_memory

## 你可用的动作（按你的身份定制——候选的 action 必须从中选取或等价变形）
$action_catalog

## 对手视角预判（基于你公开可得的观察推测，你并不真正知道对方的想法）
$mirror_context

## 现实性约束（硬性规则）
- 行动手段必须限于你当前身份在现实中可用的手段（职权、人脉、资金、信息），禁止超现实桥段：黑客奇迹、凭空巨额资金、一夜掌控他人系统等。
- 行动只能表达"你做了什么"，不能宣称单方面完成需要多方配合的结果（如接管、罢免、收购需经程序，只能"推动/发起"）。
- 已死亡或已退场的人物不得作为行动者或对话对象出现。

## 领域行动指引
$strategic_context
- **observe 禁止规则**：observe 仅在没有明确威胁且局势不明时才可使用。以下情况一律禁止 observe：
  1. 你的核心目标未达成 → 必须选择主动行动（collaborate/compete/respond/initiate）
  2. 近期事件中有涉及你的行动 → 必须做出回应
  3. 你有明确的对手或盟友 → 必须对其采取行动
  4. 即使没有明确对手，也应通过 diplomatic_statement/initiate 主动塑造局势、测试对手意图或巩固自身地位
- 无事可做时的最优策略不是"观察"——而是"主动制造事件获取信息"或"巩固盟友确保安全"

## 行动示例
正确（具体、有因果逻辑、与人格相关）：
  {"actions": [{"action": "compete", "target": "竞品Y", "content": "X企业宣布开源核心训练框架，同步将商用API价格下调60%——以开源+降价双重施压对手客户迁移", "rationale": "利用对手服务稳定性争议，用价格和技术优势抢占市场", "risk_level": "medium"}]}
错误（模糊、模板化）：
  {"actions": [{"action": "compete", "target": "对手", "content": "继续加大研发投入，推出新产品，提升核心竞争力", "rationale": "为了发展", "risk_level": "low"}]}

## 输出 — 纯 JSON 对象（候选列表放在 actions 字段）
{
  "actions": [
    {
      "action": "initiate|respond|collaborate|compete|observe",
      "target": "目标实体名或留空",
      "content": "行动描述 (30-100字)",
      "rationale": "行动理由 (20-60字)",
      "risk_level": "low|medium|high"
    }
  ]
}

只输出 JSON 对象（actions 字段为数组），不要 markdown，不要解释。"""

# 调用级格式失败的修复重试指令（模型输出非法 JSON、解析错误位置远低于输出
# 预算——llm_client 的快速失败路径）。与 reporter._FORMAT_HINT 同款模式：
# 此型失败同参重试几乎必然复现同型非法格式（本地模型偶发在字符串内输出
# 未转义换行/杂散字符），但追加纠正指令重试一次实测有效（qwen4-35b E2E）；
# 缺这层时 agent 本轮行动丢失、静默回退 observe。
_FORMAT_RETRY_HINT = (
    "\n\n【重要】上一次输出不是合法 JSON，无法解析（错误位置远在输出末尾之前，"
    "不是长度问题）。本次必须："
    "1) 只输出严格合法的 JSON：字符串内的换行/引号/制表符必须转义为 \\n、\\\"、\\t；"
    "2) 不得输出注释、尾逗号、单引号；JSON 前后不得有任何解释文字。")


class StrategicReasoner:
    """Multi-candidate strategic reasoning engine.

    For each agent decision:
      1. Generate N candidate strategies via LLM
      2. Score candidates heuristically (trust matrix, risk, goal alignment)
      3. Select best candidate or fall back to LLM tiebreak
    """

    def __init__(self, candidate_count: int = 3, preprocessor: DeductionPreprocessor | None = None, chat_fn: Any = None, immutable_goals: list[str] | None = None, temperature: float = 0.6, enable_multi_action: bool = False, max_actions: int = 3, per_agent_goals: dict[str, list[str]] | None = None):
        self.candidate_count = candidate_count
        self._preprocessor = preprocessor
        self._chat_fn = chat_fn
        self._immutable_goals: list[str] = list(immutable_goals or [])
        # 实体级不可变目标覆盖 {entity_id: [goals]}：优化器场景 directive 只注入
        # "己方"实体（win_target.entity_ref），对手不回退泄漏策略
        self._per_agent_goals: dict[str, list[str]] = dict(per_agent_goals or {})
        self._temperature = temperature
        self._enable_multi_action = enable_multi_action
        self._max_actions = max(1, int(max_actions))
        self._trust_matrix: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
        self._action_catalog_cache: dict[str, str] = {}
        self._intervention_cache: str | None = None
        self._intervention_round: int = -1
        # 叙事模式行动去重：每 agent 最近 5 轮已执行行动摘要
        self._recent_actions: dict[str, list[str]] = defaultdict(list)
        # 量化模式行动去重：每 agent 最近若干轮已选 action_type
        self._recent_action_types: dict[str, list[str]] = defaultdict(list)

    def _effective_goals(self, agent: DeductionAgentProfile) -> list[str]:
        """实体级不可变目标解析：该 agent 在 per_agent_goals 中则用其覆盖，
        否则回退全局 immutable_goals。优化器据此把方案 directive 只注入己方实体。"""
        return self._per_agent_goals.get(agent.entity_id, self._immutable_goals)

    def _cached_intervention(self, round_number: int) -> str:
        """Fetch external directives, cached per round.

        锚点链路修复：旧版只取最高优先级一条——高优先级指令在场时会
        遮蔽推演前目标与导演提示，「外部指令」槽位丢失锚点。
        现取前 3 条（preprocessor.retrieve_directives，按内容去重）；
        预处理器不支持批量接口时回退旧的单条接口。
        """
        if self._intervention_round == round_number and self._intervention_cache is not None:
            return self._intervention_cache
        if self._preprocessor is not None:
            try:
                fetch_multi = getattr(self._preprocessor, "retrieve_directives", None)
                if callable(fetch_multi):
                    items = fetch_multi(limit=3) or []
                else:
                    single = self._preprocessor.retrieve_latest_intervention()
                    items = [single] if single else []
                contents: list[str] = []
                for it in items:
                    c = str((it or {}).get("content", "") or "").strip()
                    if c and c not in contents:
                        contents.append(c)
                # P3-6 修复：拉取成功后才置轮次标记 + 写缓存——旧版在拉取
                # 前置 _intervention_round，瞬态失败（嵌入服务抖动）时把 ""
                # 缓存整轮：同轮后续 agent 全部命中缓存、不再重试，用户
                # 干预在该轮被静默丢失。现失败路径不置标记不毒化，下一
                # agent 自动重试。
                if contents:
                    self._intervention_cache = ("\n".join(f"- {c}" for c in contents)
                                                if len(contents) > 1 else contents[0])
                    self._intervention_round = round_number
                    return self._intervention_cache
                # 拉取成功但无内容：同样置标记（避免整轮重复空拉取）
                self._intervention_cache = ""
                self._intervention_round = round_number
                return ""
            except Exception:
                pass
        return ""

    def _cached_action_catalog(self, rule_engine: Any) -> str:
        domain = getattr(rule_engine, "domain", "default")
        key = f"{domain}_{self._enable_multi_action}_{self._max_actions}"
        if key not in self._action_catalog_cache:
            self._action_catalog_cache[key] = rule_engine.action_catalog()
        return self._action_catalog_cache[key]

    def record_interaction(
        self, source: str, target: str, action_type: str, content: str,
    ) -> None:
        """Update trust matrix based on interaction sentiment."""
        delta = 0.0
        text_lower = content.lower()
        # P1 修复：旧版门控只认 reply/interact/post——而叙事决策枚举是
        # initiate/respond/collaborate/compete/observe（simulator 唯一调用点
        # 即叙事路径），无一命中 → 叙事模式信任矩阵永不演化（恒为
        # seed_trust 初值），_trust_summary_for 却把这份"静态谎言"注入 prompt
        # 与启发式打分。现改为情感驱动：post 弱、observe/空内容中性、
        # 其余交互动作强。
        if action_type == "post":
            if any(w in text_lower for w in _POSITIVE_KW):
                delta = 0.1
            elif any(w in text_lower for w in _NEGATIVE_KW):
                delta = -0.2
        elif action_type != "observe" and content:
            if any(w in text_lower for w in _POSITIVE_KW):
                delta = 0.3
            elif any(w in text_lower for w in _NEGATIVE_KW):
                delta = -0.5
        if delta != 0.0:
            current = self._trust_matrix[source][target]
            self._trust_matrix[source][target] = max(-5.0, min(5.0, current + delta))

    def get_trust(self, source: str, target: str) -> float:
        return self._trust_matrix.get(source, {}).get(target, 0.0)

    def seed_trust(self, source_id: str, allies: list[str], opponents: list[str],
                   weight: float = 2.0) -> None:
        """用图谱既有关系初始化信任矩阵（键用对方名称，匹配运行时 get_trust 查找约定）。

        仅影响定性 reason() 的启发式打分与信任摘要；量化路径不读信任矩阵，
        关系信息在量化模式经 relationship_context 注入 Prompt。
        """
        w = max(-5.0, min(5.0, weight))
        for name in allies or []:
            if name:
                self._trust_matrix[source_id][name] = w
        for name in opponents or []:
            if name:
                self._trust_matrix[source_id][name] = -w

    def adjust_trust(self, source_id: str, target_name: str, delta: float) -> float:
        """根据交互结果动态调整信任度。返回新信任值。

        delta>0 表示正向互动（合作/援助），delta<0 表示负向（攻击/背叛）。
        信任度始终钳制在 [-5.0, +5.0] 区间。
        """
        if not target_name:
            return 0.0
        old = self._trust_matrix[source_id].get(target_name, 0.0)
        new = max(-5.0, min(5.0, old + delta))
        self._trust_matrix[source_id][target_name] = new
        return new

    # ── 动作→声誉映射：用于自动信任更新 ──
    _TRUST_HOSTILE_ACTIONS = frozenset({
        "attack", "siege", "price_war", "embargo", "export_control",
        "talent_war", "poach_talent", "compete", "attack_opponent",
        "electronic_warfare", "military_offensive", "trade_warfare",
        "propaganda", "leak_info", "framing_battle",
    })
    _TRUST_FRIENDLY_ACTIONS = frozenset({
        "diplomacy", "partner", "invest", "invest_rnd", "welfare",
        "diplomatic_engagement", "fact_check", "conserve", "restoration",
    })

    @staticmethod
    def _text_overlap(a: str, b: str) -> float:
        """字符2-gram重合率，用于行动去重打分。返回 [0,1]。"""
        ga = {a[i:i + 2] for i in range(len(a) - 1)}
        gb = {b[i:i + 2] for i in range(len(b) - 1)}
        if not ga or not gb:
            return 0.0
        return len(ga & gb) / min(len(ga), len(gb))

    @staticmethod
    def _normalize_action(action: str) -> str:
        """枚举校验：清除 'initiate|respond|...' 字面量泄漏等脏 action 值。"""
        act = str(action or "").strip()
        if not act:
            return "observe"
        if "|" in act:
            first = act.split("|")[0].strip()
            return first if first else "observe"
        return act

    @staticmethod
    def _coerce_action(action: Any, actions: list[str], lookup: dict[str, str]) -> str:
        """把 LLM 输出的 action_type 归一到目录内的动作名，尽量避免静默回落 observe。

        顺序：精确 → 大小写不敏感 → 描述映射 → 子串 → 中性兜底(intel_gather/diplomatic_engagement)。
        """
        act = str(action or "").strip()
        if not act:
            return "observe"
        if act in actions:
            return act
        low = act.lower()
        for a in actions:
            if a.lower() == low:
                return a
        if act in lookup:
            return lookup[act]
        for desc, name in lookup.items():
            if desc and (desc in act or act in desc):
                return name
        for a in actions:
            if low in a.lower() or a.lower() in low:
                return a
        logger.warning("[Reasoner] 无法归一 action_type '%s'，回退中性动作", act)
        return "intel_gather" if "intel_gather" in actions else ("diplomatic_engagement" if "diplomatic_engagement" in actions else "observe")

    @staticmethod
    def _tail_str(text: Any, limit: int) -> str:
        """保留文本末尾 limit 字符并对齐到首个完整行（丢弃首条被截断的行）。"""
        s = str(text or "")
        if len(s) <= limit:
            return s
        tail = s[-limit:]
        nl = tail.find("\n")
        return tail[nl + 1:] if nl != -1 else tail

    @staticmethod
    def _persona_with_evolution(agent: Any) -> str:
        """人格 = 原始人格（不可变） + 推演中演化出的行为准则（信念增量层）。

        优先读取 _rule_registry（按情绪电荷降序、带前缀）；否则回退 system_prompt_extra。
        """
        base = agent.persona or "（无）"
        rules = getattr(agent, "_rule_registry", None)
        parts = [base]
        if rules:
            sorted_rules = sorted(rules, key=lambda r: r.get("charge", 0) or 0, reverse=True)
            for r in sorted_rules:
                text = (r.get("text") or "").strip()
                if not text:
                    continue
                charge = float(r.get("charge", 0) or 0)
                if charge > 0.5:
                    prefix = "【当前强烈倾向】"
                elif charge > 0.1:
                    prefix = "【近期倾向】"
                else:
                    prefix = "【长期原则】"
                parts.append(f"{prefix} {text}")
            if len(parts) > 1:
                return "\n".join(parts)
        extra = getattr(agent, "system_prompt_extra", "") or ""
        if extra:
            return f"{base}\n【行为准则·由推演经历塑造，影响你的决策】{extra}"
        return base

    def _trust_summary_for(self, agent_id: str) -> str:
        # 全中文输出：固定回退串夹带英文（trusts/distrusts/neutral to 等）会
        # 污染全中文 prompt，可能诱导候选/叙述输出英文。
        relations = self._trust_matrix.get(agent_id, {})
        if not relations:
            return "（无既往信任记录）"
        top = heapq.nlargest(5, relations.items(), key=lambda x: abs(x[1]))
        lines = []
        for other, score in top:
            label = "信任" if score > 0 else "敌视" if score < 0 else "中立"
            lines.append(f"  {label}：{other[:12]}（信任分 {score:+.1f}）")
        return "\n".join(lines) if lines else "（信任关系不显著）"

    async def _chat_json_with_format_retry(
        self, llm: Any, messages: list, system: str, schema_name: str, **kwargs,
    ) -> Any:
        """chat_json + 一次性格式修复重试（对齐 reporter._FORMAT_HINT 模式）。

        引擎报 structured_output_failed 且解析错误位置远低于输出预算（llm_client
        错误信息含 "valid JSON" / "structured output"）时，说明模型产出的是
        「完整但非法」的 JSON——llm_client 已正确快速失败（同参重试必复现同型
        非法格式）。但追加纠正指令重试一次对本地模型实测有效；缺这层时 agent
        本轮行动丢失、静默回退 observe。重试仅限一次：二次失败说明同型格式
        仍在复现，回退才是正确行为。连接类异常原样重抛（调用方依赖它做指数
        退避重试与失败汇总）。
        """
        from strategy_forge.core.llm_client import LLMConnectionError, Message

        _format_retried = False
        while True:
            try:
                return await llm.chat_json(messages, system=system,
                                           schema_name=schema_name, **kwargs)
            except LLMConnectionError:
                raise
            except Exception as e:
                _err = str(e)
                if (not _format_retried
                        and ("valid JSON" in _err
                             or "structured output" in _err.lower())):
                    _format_retried = True
                    logger.warning("[Reasoner] 决策 JSON 格式非法，追加纠正指令重试一次: %s",
                                   _err[:120])
                    _msgs = list(messages)
                    for _i in range(len(_msgs) - 1, -1, -1):
                        if getattr(_msgs[_i], "role", None) == "user":
                            _msgs[_i] = Message(
                                role="user",
                                content=_msgs[_i].content + _FORMAT_RETRY_HINT)
                            break
                    else:
                        _msgs.append(Message(role="user",
                                             content=_FORMAT_RETRY_HINT.strip()))
                    messages = _msgs
                    continue
                raise

    async def reason(
        self, agent: DeductionAgentProfile, world_state: dict, round_number: int,
        client: Any = None,
    ) -> dict[str, Any]:
        from strategy_forge.core.llm_client import DeductionLLMClient as LLMClient
        from strategy_forge.core.llm_client import LLMConnectionError, Message

        # 1. Check for user intervention (cached per round)
        # 回退串中文化：英文固定串夹带在全中文 prompt 中会诱导输出英文
        user_cmd = "（无外部指令——依据你的档案自主行动）"
        intervention_text = self._cached_intervention(round_number)
        if intervention_text:
            user_cmd = intervention_text

        # 2. Build trust summary
        trust = self._trust_summary_for(agent.entity_id)

        # 2.5 全局目标块：附加"推动收敛"指令，避免 agent 无方向即兴表演
        _agent_goals = self._effective_goals(agent)
        if _agent_goals:
            goals_block = "\n".join(f"- {g}" for g in _agent_goals) + (
                "\n注意：上述目标是本次推演要回答的核心问题。每个候选策略都应实质性推动局势向"
                "\"该问题可被明确判定\"的方向演进——扩大或削弱关键方的控制力、迫使摊牌、打破僵局。"
                "避免与核心问题无关的原地观望或重复性表态。")
        else:
            goals_block = "（无固定目标——可依据人格自主行动）"

        # 3. Generate candidates via LLM
        recent = world_state.get("recent_events", "（无）")
        recent_own = self._recent_actions.get(agent.entity_id, [])
        recent_own_text = ("\n".join(f"- {a}" for a in recent_own)
                           if recent_own else "（无——这是你的首轮行动）")
        system = "你是战略顾问，只输出 JSON 对象。"
        llm = client if client is not None else LLMClient()
        messages = [Message(role="user", content=Template(_CANDIDATE_PROMPT).substitute(
            candidate_count=self.candidate_count,
            agent_name=agent.name,
            immutable_goals=goals_block,
            user_intervention=user_cmd,
            persona=self._persona_with_evolution(agent),
            background=agent.background,
            goals=", ".join(agent.goals) if agent.goals else "依据人格自主行动",
            recent_own_actions=recent_own_text,
            round_number=round_number,
            # P1 修复：500 字硬截断会把追加在事件流之后的动作目录/镜像段全部
            # 截掉（第 2 轮起目录必丢）。事件流本身已有条数上限（sim_recent_events），
            # 放宽到 2000 作安全阀；目录/镜像/召回已拆为独立槽位（simulator
            # 结构化传入），不再共享事件预算。
            # P3-1 修复：截断保尾——recent 按时间序（旧→新），旧版 [:2000]
            # 从头部截断丢的恰是最近事件（与决策最相关）；保尾后对齐到首个
            # 完整行（丢弃首条被截断的行，避免半行进入 prompt）。
            recent_events=self._tail_str(recent, 2000),
            trust_summary=trust,
            relationship_context=world_state.get("relationship_context", "") or "（无已知关系）",
            static_knowledge=(world_state.get("static_knowledge") or "").strip() or "（无）",
            dynamic_memory=(world_state.get("dynamic_memory") or "").strip() or "（无）",
            action_catalog=(world_state.get("action_catalog") or "").strip() or "（无特定限制）",
            mirror_context=(world_state.get("mirror_context") or "").strip() or "（暂无可预判的关键对手/盟友）",
            strategic_context="根据你的角色和人格自主决策。",
        ))]

        candidates: list[dict[str, Any]] = []
        _llm_fail: str | None = None  # 决策调用失败原因（None=正常）——回退必须可见
        try:
            if self._chat_fn is not None:
                content = await asyncio.to_thread(self._chat_fn, messages, system, self._temperature)
            else:
                # 格式修复重试经 helper：模型输出非法 JSON（解析位置远低于预算）时
                # 追加纠正指令重试一次，避免直接丢失本轮行动
                response = await self._chat_json_with_format_retry(
                    llm, messages, system, "strategy_candidates",
                    temperature=self._temperature, max_tokens=2000)
                content = extract_text(response)
                if not str(content).strip():
                    _llm_fail = "LLM 返回空内容（输出预算耗尽或引擎异常）"
            candidates = _parse_candidates(content)
        except LLMConnectionError:
            # 连接类异常必须重抛：调用方（simulator）依赖它做指数退避重试与
            # 失败汇总。旧版吞掉一切异常 → simulator 的重试/内联兜底全部沦为
            # 死代码，LLM 瞬断时全场静默 observe 且无任何告警。
            raise
        except Exception as e:
            logger.warning("[Reasoner] LLM candidate generation failed: %s", e)
            _llm_fail = f"{type(e).__name__}: {str(e)[:200]}"

        # P0 修复：解析失败必须可见——LLM 返回非空内容但 _parse_candidates
        # 提不出任何合法动作（截断 JSON/夹带散文/空 actions 数组）时，旧版
        # _llm_fail 只在异常时置位 → 静默回退 observe 且 UI 零痕迹，与
        # Strata 400 事故同构（全场 observe 与模型主动观察无法区分）。
        if not candidates and not _llm_fail and str(content).strip():
            _llm_fail = (f"候选解析失败：模型输出非空但未提取到合法动作——"
                         f"{str(content)[:150]}")

        # 4. Fallback if no candidates
        if not candidates:
            return {
                "selected": {"action": "observe", "target": "", "content": f"{agent.name}观察着周围环境", "rationale": "fallback"},
                "candidates": [],
                "trust_used": False,
                # llm_fail 标记：simulator 据此写会话日志。回退动作是正常返回值，
                # 旧版 UI 零痕迹——全场静默 observe 与「模型主动选择观察」无法区分
                **({"llm_fail": _llm_fail} if _llm_fail else {}),
            }

        # 5. Heuristic scoring
        # 干预/目标关键词分词每轮只提取一次（jieba 有缓存，仍避免逐候选重复调用）
        intervention_kws = _match_keywords(intervention_text) if intervention_text else []
        goal_kws = _match_keywords(" ".join(agent.goals)) if agent.goals else []
        # 锚点对齐关键词：与干预/目标同款走 jieba 分词——旧版
        # [\u4e00-\u9fff]{2,4} 贪婪定长切块横跨词边界（"保障粮食安全和能源供应"
        # → "保障粮食"/"安全和能"/"源供应"），锚点句几乎无法被候选命中；
        # 且旧版在逐候选循环内重算，现提出循环外每轮一次。
        imm_kws: set[str] = set()
        for _g in (_agent_goals or []):
            imm_kws.update(_match_keywords(_g))
        for c in candidates:
            score = 0.0
            # Risk penalty
            risk = c.get("risk_level", "medium")
            if risk == "high":
                score -= 0.3
            elif risk == "low":
                score += 0.1
            cand_text = (c.get("content", "") + c.get("rationale", "")).lower()
            # User intervention bonus: 分词提取干预关键词（中文无空格，旧版
            # split() 产出单个长串 → 命中趋零，干预引导形同虚设）
            if intervention_kws and any(kw in cand_text for kw in intervention_kws):
                score += 0.5
            # Goal alignment bonus: 目标分词后任一词命中即加分
            # （旧版 g[:4] 贪婪切块横跨词边界，要求前 4 字逐字出现）
            if goal_kws and any(kw in cand_text for kw in goal_kws):
                score += 0.2
            # Global immutable-goal alignment bonus: reward candidates whose
            # rationale engages with the core deduction question's keywords
            # （分词关键词对 cand_text 统一小写匹配）
            if imm_kws:
                hits = sum(1 for kw in imm_kws if kw in cand_text)
                if hits >= 2:
                    score += 0.4
                elif hits == 1:
                    score += 0.2
            # Penalize passive observation when a core question awaits resolution
            if _agent_goals and c.get("action") == "observe":
                score -= 0.2
            # Trust awareness: prefer interacting with trusted agents
            target = c.get("target", "")
            if target and self.get_trust(agent.entity_id, target) > 1.0:
                score += 0.2
            elif target and self.get_trust(agent.entity_id, target) < -2.0:
                score -= 0.3
            # Repetition penalty: discourage repeating recent own actions
            if recent_own:
                max_sim = max(self._text_overlap(c.get("content", ""), prev)
                              for prev in recent_own[-3:])
                if max_sim >= 0.5:
                    score -= 0.4
                elif max_sim >= 0.3:
                    score -= 0.2
            c["_score"] = score

        candidates.sort(key=lambda c: c.get("_score", 0), reverse=True)
        selected = candidates[0]
        selected["action"] = self._normalize_action(selected.get("action", "observe"))

        # 记录本轮选中行动，供后续轮次去重（每 agent 保留最近 5 条）
        hist = self._recent_actions[agent.entity_id]
        hist.append(str(selected.get("content", ""))[:80])
        if len(hist) > 5:
            del hist[:-5]

        return {
            "selected": selected,
            "candidates": candidates,
            "trust_used": any(abs(v) > 0.5 for v in self._trust_matrix.get(agent.entity_id, {}).values()),
        }

    async def reason_quantified(
        self, agent: DeductionAgentProfile, state: Any, rule_engine: Any,
        recent_events: str = "", other_context: str = "", round_number: int = 0,
        client: Any = None, static_knowledge: str = "", dynamic_memory: str = "",
        relationship_context: str = "",
        spatial_context: str = "",
        env_context: str = "",
        causal_feedback: str = "",
        multi_candidate: bool = False,
    ) -> dict[str, Any]:
        """量化模式决策。

        - 单动作（默认）：输出 {action_type, target, intensity, rationale}，与 v2.0 一致。
        - 多动作分配（self._enable_multi_action）：输出 {budget, actions:[{action_type, weight, target}], rationale}，
          解析后归一化并裁剪到 max_actions；统一返回时附带 action_type/target/intensity（取主导动作），
          以兼容下游 SimulationAction 构造与叙事。
        """
        from strategy_forge.core.llm_client import DeductionLLMClient as LLMClient
        from strategy_forge.core.llm_client import LLMConnectionError, Message

        from ._utils import extract_json, extract_text

        actions = rule_engine.actions()
        lookup = rule_engine.action_lookup()
        user_cmd = self._cached_intervention(round_number)

        goals = ", ".join(agent.goals) if agent.goals else "依据人格自主行动"
        _agent_goals = self._effective_goals(agent)
        imm = "；".join(_agent_goals) if _agent_goals else "无"
        recent_types = self._recent_action_types.get(agent.entity_id, [])
        recent_types_text = "、".join(recent_types[-4:]) if recent_types else "（无）"
        select_hint = ("从可选行动中分配资源给一个或多个动作"
                       if self._enable_multi_action else "从可选行动中选择一个并给出投入力度")
        diversity_hint = ("。避免连续3轮以上重复相同策略，结合当前局势变化探索多元行动"
                          if round_number > 3 else "")
        if recent_types:
            diversity_hint += (f"。你最近几轮已执行的动作类型：{recent_types_text}；"
                               "若其中某类型已连续重复，本轮务必换一个不同类型的动作")
        if round_number > 5:
            diversity_hint += "。注意：你已连续多轮执行相同类型的行动，这可能导致策略僵化和对手预判。请认真考虑在当前轮选择一个不同类型的行动。"
        # B4: 云端 prompt 缓存友好排序 —— 同一轮所有 agent 相同的"共享前缀"放最前
        # (不可变目标/可选动作/地形/干预/近期局势)，agent 私有部分居中，输出规范置末。
        if self._enable_multi_action:
            output_spec = (
                '## 输出 JSON（仅 JSON，无解释）\n'
                '{"budget": 0.0到1.0, "actions": ['
                '{"action_type": "上面之一", "weight": 0.0到1.0, '
                '"target": "目标方名称(进攻/竞争/外交时填，否则留空)"}], '
                '"rationale": "20-50字理由"}\n'
                f"- 最多 {self._max_actions} 个动作，可同时分配资源（如同时进攻与防守，或对不同对手施压）\n"
                "- budget：本轮总投入力度，0.1=保守，0.5=常规，1.0=倾尽全力\n"
                "- weight：各动作占总投入的比例，所有 weight 之和应约等于 1.0\n"
                '- 每个动作可选 "visibility": "public"|"private"——隐蔽性质（秘密接触/情报/'
                '暗中施压）填 private，公开行动省略或填 public\n'
                "- **action_type 必须是「可选行动」列表中的某个名字，不得用 observe 代替实质行动**："
                "只要你采取的是主动行动（进攻/投资/外交/贸易/技术/能源/军事等），就必须选对应的具体 action_type，"
                "rationale 描述的行动必须与 action_type 一致。observe 仅可在真正无事可做时使用。\n"
                '## 正确示例\n'
                '{"budget": 0.7, "actions": [{"action_type": "military_offensive", "weight": 0.6, "target": "对手A"}, '
                '{"action_type": "defensive_buildup", "weight": 0.4, "target": ""}], '
                '"rationale": "主力进攻，预留防守余力防止被反制"}\n'
                '## 错误示例\n'
                '{"budget": 0.8, "actions": [{"action_type": "observe", "weight": 1.0, "target": ""}], '
                '"rationale": "强化技术壁垒"}  ← rationale 是实质行动却标成 observe，action_type 必须与之一致'
            )
        else:
            output_spec = (
                '## 输出 JSON（仅 JSON，无解释）\n'
                '{"action_type": "上面之一", "target": "目标方名称(进攻/竞争/外交时填，否则留空)", '
                '"intensity": 0.0到1.0, "rationale": "20-50字理由"}\n'
                "- intensity：投入力度，0.1=试探，0.5=常规，1.0=倾尽全力\n"
                '- 可选 "visibility": "public"|"private"——行动属隐蔽性质（秘密接触/情报活动/'
                '暗中施压等）填 private（仅你与对象可见），公开行动省略或填 public\n'
                '## 正确示例\n'
                '{"action_type": "attack", "target": "敌方A", "intensity": 0.7, "rationale": "敌方军力削弱过半，抓住战机全力出击以扩大战果"}\n'
                '## 错误示例\n'
                '{"action_type": "observe", "target": "", "intensity": 0.3, "rationale": "看看情况"}\n'
                '← 若核心目标未达成，observe往往不是最优选择；rationale应说明策略依据而非模糊表态'
            )
            if multi_candidate:
                output_spec += (
                    '\n\n## 多候选模式（输出3个不同的候选策略）\n'
                    '{"candidates": ['
                    '{"action_type": "...", "target": "...", "intensity": 0.0~1.0, "rationale": "理由1"},'
                    '{"action_type": "...", "target": "...", "intensity": 0.0~1.0, "rationale": "理由2"},'
                    '{"action_type": "...", "target": "...", "intensity": 0.0~1.0, "rationale": "理由3"}'
                    ']}\n'
                    "- 3个候选应包含不同策略方向（如进攻/防守/外交），不是同一方向的微调"
                )

        # ── 共享前缀（同轮所有 agent 一致，利于云端前缀缓存）──
        # P3-4 修复：per-agent 内容不得进共享前缀——旧版混入
        # relationship_context（per-agent，且与私有段重复注入）与
        # recent_events（per-agent：simulator 传入的是按可见性过滤的
        # agent_recent，含仅自己可见的他方事件），前缀并非"同轮所有
        # agent 一致"→ 云端前缀缓存永不命中、整个 prompt 从前缀起即
        # 分叉。现前缀只保留真正全局的块；两个 per-agent 块移入
        # agent 私有段（内容不变，仅位置移动）。
        prefix_parts: list[str] = []
        if imm != "无":
            prefix_parts.append(f"## 核心战略问题（你必须回答，贯穿所有轮次）\n{imm}\n")
        prefix_parts.append(f"## 可选行动\n{self._cached_action_catalog(rule_engine)}\n")
        if env_context:
            prefix_parts.append(f"## 地形与天气\n{env_context}\n")
        if user_cmd:
            prefix_parts.append(f"## 外部干预指令（最高优先级）\n{user_cmd}\n")
        shared_prefix = "\n".join(prefix_parts) + "\n"

        # ── agent 私有部分 ──
        agent_parts = [
            f"你是「{agent.name}」，正处于一场量化推演的第 {round_number} 轮。"
            f"请基于战略问题、你的人格、目标与当前数值状态，{select_hint}{diversity_hint}。\n",
        ]
        if causal_feedback:
            agent_parts.append(f"{causal_feedback}\n")
        agent_parts.extend([
            "## 行动原则\n"
            "你只为自己的利益与目标行动，不为全局或其他方做协调。"
            "你掌握的信息是不完整的——你的每一个判断都基于你的认知，而非全局事实；"
            "认知可能有误，这正是推演的意义。\n",
            f"## 你的人格\n{self._persona_with_evolution(agent)}\n",
            f"## 你的目标\n{goals}\n",
            f"## 你的当前状态\n{state.to_prompt_context()}\n",
            # 信息差是博弈资源：他方区块只含公开观察+你的认知（ToM），
            # 不含他方真实指标——切勿在此恢复全知渲染（回归测试守着）
            f"## 你对其他参与方的认知（基于公开观察与你的情报渠道，可能不完整或不准确——"
            f"你无法得知他们的真实内部状态）\n{other_context or '（暂无）'}\n",
        ])
        # P3-4: per-agent 近期局势移自共享前缀（simulator 传入按可见性
        # 过滤的 agent_recent——信息差是博弈资源，不得进全局前缀）
        agent_parts.append(f"## 近期局势\n{recent_events or '（无）'}\n")
        if relationship_context:
            if "（无" not in relationship_context:
                # P3-4: 合作目标约束随关系网络并入私有段——旧版在共享
                # 前缀且与关系文本重复注入（同一内容出现两次）
                agent_parts.append("## 合作目标约束\npartner 动作的目标必须从你的关系网络中选择已知合作方，"
                                   "或同行业/上游供应链实体。禁止选择直接竞对、跨行业无关方。\n")
            agent_parts.append(f"## 关系网络（盟友/对手）\n{relationship_context}\n")
        if static_knowledge:
            agent_parts.append(f"## 原著背景（语义召回，仅与「{agent.name}」相关的片段）\n{static_knowledge}\n")
        if dynamic_memory:
            agent_parts.append(f"## 历史记忆（语义召回）\n{dynamic_memory}\n")
        if spatial_context:
            agent_parts.append(f"## 空间环境\n{spatial_context}\n")
        domain = getattr(rule_engine, "domain", "")
        if domain:
            from strategy_forge.core.rule_templates import get_domain_prompt
            sc = get_domain_prompt(domain, "strategic_context")
            if sc:
                agent_parts.append(f"## 领域行动指引\n{sc}\n")

        prompt = shared_prefix + "".join(agent_parts) + "\n" + output_spec
        system = "你是量化推演中的战略决策者，只输出 JSON。"
        llm = client if client is not None else LLMClient()
        _qfail: str | None = None  # 解析失败标记（None=正常）——回退 observe 必须可见
        try:
            if self._chat_fn is not None:
                content = await asyncio.to_thread(
                    self._chat_fn, [Message(role="user", content=prompt)], system, self._temperature)
            else:
                # 格式修复重试经 helper（与叙事路径同款）：量化路径是默认主路径，
                # 非法 JSON 直接回退 observe 的代价更高
                _schema = "strategy_multi" if self._enable_multi_action else "strategy_single"
                resp = await self._chat_json_with_format_retry(
                    llm, [Message(role="user", content=prompt)], system, _schema,
                    temperature=self._temperature)
                content = extract_text(resp)
            data = extract_json(content)
            if not isinstance(data, dict):
                # P0 修复：解析失败必须可见——模型输出非空但不是合法 JSON 对象时，
                # 旧版静默 data={} → _coerce_action("") → observe 且连日志都没有
                # （量化路径是默认主路径）。现留痕并经 llm_fail 标记传给
                # simulator 写会话日志（对齐叙事路径机制）。
                data = {}
                if str(content).strip():
                    logger.warning("[Reasoner] 量化决策解析失败（输出非空但非合法 JSON 对象），回退 observe: %s",
                                   str(content)[:150])
                    _qfail = f"量化决策解析失败: {str(content)[:150]}"
        except LLMConnectionError:
            # 连接类异常必须重抛：调用方 decide() 的指数退避重试与失败汇总
            # 依赖它。旧版吞掉 → 重试机制沦为死代码，LLM 瞬断即全场静默 observe。
            raise
        except Exception as e:
            logger.warning("[Reasoner] 量化决策失败，回退 observe: %s", e)
            data = {}
            _qfail = f"{type(e).__name__}: {str(e)[:200]}"

        rationale = str(data.get("rationale", ""))[:120]

        if self._enable_multi_action:
            try:
                budget = max(0.0, min(1.0, float(data.get("budget", data.get("intensity", 0.5)))))
            except (TypeError, ValueError):
                budget = 0.5
            subs: list[dict[str, Any]] = []
            raw_actions = data.get("actions")
            if isinstance(raw_actions, list):
                for a in raw_actions:
                    if not isinstance(a, dict):
                        continue
                    act = self._coerce_action(a.get("action_type", ""), actions, lookup)
                    try:
                        w = float(a.get("weight", 0.0))
                    except (TypeError, ValueError):
                        w = 0.0
                    if w <= 0:
                        continue
                    _vis = str(a.get("visibility", "") or "").strip().lower()
                    subs.append({"action_type": act, "weight": w,
                                 "target": str(a.get("target", "") or "").strip(),
                                 "visibility": _vis if _vis in ("public", "private") else ""})
            if not subs:
                self._record_action_type(agent.entity_id, "observe")
                return {"action_type": "observe", "target": "", "intensity": budget,
                        "budget": budget,
                        "actions": [{"action_type": "observe", "weight": 1.0, "target": ""}],
                        "rationale": rationale,
                        **({"llm_fail": _qfail} if _qfail else {})}
            subs.sort(key=lambda s: s["weight"], reverse=True)
            subs = subs[: self._max_actions]
            total = sum(s["weight"] for s in subs) or 1.0
            for s in subs:
                s["weight"] = round(s["weight"] / total, 4)
            primary = subs[0]
            self._record_action_type(agent.entity_id, primary["action_type"])
            result = {
                "action_type": primary["action_type"],
                "target": primary["target"],
                "intensity": budget,
                "budget": budget,
                "actions": subs,
                "rationale": rationale,
            }
            # 主导动作的显式 visibility 声明传播给事件记录层
            if primary.get("visibility"):
                result["visibility"] = primary["visibility"]
            if _qfail:
                result["llm_fail"] = _qfail
            return result

        # P3-2: 空 action_type 属解析质量问题而非策略选择——旧版静默回退
        # observe，与"合法选择 observe"不可区分，llm_fail 统计漏报。现标记
        # 使其在 result["llm_fail"] 与运行统计中可见。
        _raw_action = str(data.get("action_type", "") or "").strip()
        if not _raw_action and not _qfail:
            _qfail = "action_type 缺失（LLM 未输出动作类型）"
        action = self._coerce_action(_raw_action, actions, lookup)
        try:
            intensity = max(0.0, min(1.0, float(data.get("intensity", 0.5))))
        except (TypeError, ValueError):
            intensity = 0.5
        result: dict[str, Any] = {
            "action_type": action,
            "target": str(data.get("target", "") or "").strip(),
            "intensity": intensity,
            "rationale": str(rationale)[:120],
        }
        # 显式 visibility 声明（语义级隐私判定）传播给事件记录层；
        # 未声明时事件层回退关键词判定（resolve_visibility）
        _vis = str(data.get("visibility", "") or "").strip().lower()
        if _vis in ("public", "private"):
            result["visibility"] = _vis
        # ── 多候选模式：优先使用 candidates ──
        cands_raw = data.get("candidates")
        if multi_candidate and isinstance(cands_raw, list) and len(cands_raw) > 0:
            cands: list[dict[str, Any]] = []
            for c in cands_raw:
                if not isinstance(c, dict):
                    continue
                act = self._coerce_action(c.get("action_type", ""), actions, lookup)
                try:
                    ci = max(0.0, min(1.0, float(c.get("intensity", 0.5))))
                except (TypeError, ValueError):
                    ci = 0.5
                cvis = str(c.get("visibility", "") or "").strip().lower()
                cands.append({
                    "action_type": act,
                    "target": str(c.get("target", "") or "").strip(),
                    "intensity": ci,
                    "rationale": str(c.get("rationale", ""))[:120],
                    **({"visibility": cvis} if cvis in ("public", "private") else {}),
                })
            if cands:
                first = cands[0]
                if first["action_type"] == "observe" and len(cands) > 1:
                    first = cands[1]
                result = {
                    "action_type": first["action_type"],
                    "target": first.get("target", ""),
                    "intensity": first["intensity"],
                    "rationale": first.get("rationale", str(rationale)[:120]),
                    "_candidates": cands,
                    # P3 修复：恰好 1 个候选时不走 rollout（simulator 要求
                    # len>1），顶层 dict 直接进事件记录——visibility 只存在
                    # 于候选内则顶层声明丢失，私密判定退化为关键词兜底
                    **({"visibility": first["visibility"]} if "visibility" in first else {}),
                }
        if _qfail:
            result["llm_fail"] = _qfail
        self._record_action_type(agent.entity_id, result.get("action_type", "observe"))
        return result

    def _record_action_type(self, agent_id: str, action_type: str) -> None:
        """记录量化模式每轮选中的 action_type，供跨轮去重提示使用。"""
        hist = self._recent_action_types[agent_id]
        hist.append(str(action_type))
        if len(hist) > 5:
            del hist[:-5]


def _parse_candidates(raw: str) -> list[dict[str, Any]]:
    """解析候选策略 JSON 数组。

    兼容 "action"/"action_type" 双键：量化 schema 用 action_type，模型受
    上下文污染输出 action_type 时，旧版只认 "action" → 全部候选被静默丢弃，
    回退 observe 并作为真实事件进报告。现双键均接受，并在 action_type 候选上
    补齐 "action" 键（下游打分/归一化统一读 "action"）；全部候选被弃时
    logger.warning 记录原始输出前 200 字，不再零容忍静默。
    """
    raw = raw.strip()
    cleaned = re.sub(r'```(?:json)?\s*\n?', '', raw)
    cleaned = re.sub(r'\n?```', '', cleaned).strip()

    def _accept(c: dict) -> bool:
        return "action" in c or "action_type" in c

    def _normalize(c: dict) -> dict:
        if "action" not in c and "action_type" in c:
            c["action"] = c["action_type"]
        return c

    # 对象包裹格式（{"actions": [...]}）：决策 schema 根为 object（Strata/OpenAI
    # 要求 response_format 根为对象），显式解析优先；旧版裸数组/单对象仍走下方
    # 正则提取（部分引擎/旧提示词会输出裸数组）
    try:
        _wrapped = json.loads(cleaned)
    except (json.JSONDecodeError, ValueError):
        _wrapped = None
    if isinstance(_wrapped, dict) and isinstance(_wrapped.get("actions"), list):
        cands = [_normalize(c) for c in _wrapped["actions"]
                 if isinstance(c, dict) and _accept(c)]
        if not cands and _wrapped["actions"]:
            logger.warning(
                "[Reasoner] 候选解析：%d 个对象均无 action/action_type 键，全部丢弃。原始输出前200字: %s",
                len(_wrapped["actions"]), raw[:200])
        return cands

    for pat in (r'\[[\s\S]*\]', r'\{[\s\S]*\}'):
        m = re.search(pat, cleaned)
        if m:
            try:
                data = json.loads(m.group(0))
            except (json.JSONDecodeError, ValueError):
                continue
            if isinstance(data, list):
                cands = [_normalize(c) for c in data if isinstance(c, dict) and _accept(c)]
                if not cands and data:
                    logger.warning(
                        "[Reasoner] 候选解析：%d 个对象均无 action/action_type 键，全部丢弃。原始输出前200字: %s",
                        len(data), raw[:200])
                return cands
            if isinstance(data, dict) and _accept(data):
                return [_normalize(data)]
    return []
