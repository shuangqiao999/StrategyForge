"""Phase 4: Parallel Simulation — multi-agent with dual-path vector-store memory recall.

Dual-path retrieval:
  Path A (static): retrieval from deduction_chunks table — original source material
  Path B (dynamic): retrieval from deduction_events table — simulation-generated events
"""
from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import random
import re
import uuid
import zlib
from collections.abc import Callable
from string import Template
from typing import Any

import numpy as np

from strategy_forge.core.llm_client import LLMConnectionError
from strategy_forge.storage.graph_store import DeductionGraphStore

from ._utils import extract_text
from .models import DeductionAgentProfile, SimulationAction, SimulationRound
from .orchestrator import _PhaseCancelledError
from .preprocessor import DeductionPreprocessor

logger = logging.getLogger(__name__)

_METRIC_NAME: dict[str, str] = {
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
_mn = _METRIC_NAME.get


def _delta_desc(v: float) -> str:
    """数值 → 定性描述。|v|>15 大幅, |v|>5 默认, |v|<=5 轻微。"""
    mag = abs(v)
    if mag > 15:
        return "大幅"
    if mag > 5:
        return ""
    return "轻微"


def _delta_dir(v: float) -> str:
    return "增长" if v > 0 else "消耗" if v < 0 else "持平"


def _event_visible_to(e: dict, entity_id: str, name: str = "") -> bool:
    """事件可见性判定：私密事件仅参与者（行动者或 participants 名单）可见。

    participants 为 "|" 连接名单（simulator 写入格式），按分隔符拆分后精确
    比对——子串匹配会让 observer="美国" 误中 "美国国防部"，造成私密事件
    越权泄漏（与 preprocessor P2-9 同款教训）。
    """
    if (e.get("visibility", "") or "public") != "private":
        return True
    if entity_id and e.get("agent") == entity_id:
        return True
    parts = {p.strip() for p in (e.get("participants", "") or "").split("|") if p.strip()}
    return bool(entity_id and entity_id in parts) or bool(name and name in parts)


def _render_other_entity_line(
    st_name: str, st_domain: str, st_metrics: dict[str, float],
    public_metrics: set[str], dist: float | None, tom_judgment: str,
) -> str:
    """渲染"你对该方的认知"单行（信息差原则：不含他方真实指标）。

    只含公开可观察信息：规则包声明的公开指标、空间距离（直接观察可及）、
    ToM 认知（可能错误——这正是信息差的价值）。
    旧版 to_prompt_context() 全量指标 + 多轮趋势 = 全知视角：事件层守得
    再严，一抬头看到对方血条，信息差即被绕过。

    P修复（旁路修复）：不再渲染「近期公开行动」——旧版在此直渲染最近
    公开事件原文，与 own_events 构成第二旁路：知识队列刻意延迟/失真
    压着的事件在此被原文直给。行动信息一律经知识队列（近期局势通道，
    信任度驱动的延迟/失真/衰减/谍报加成）送达。
    """
    line = f"{st_name}({st_domain})" if st_domain else st_name
    if public_metrics:
        pm = ", ".join(
            f"{_mn(k, k)}={v:.1f}"
            for k, v in (st_metrics or {}).items()
            if k in public_metrics and not k.startswith("_"))
        if pm:
            line += f": {pm}"
    if dist is not None:
        line += f"  距离: {dist:.0f}m"
    if tom_judgment:
        line += f"  你对TA的认知: {tom_judgment}"
    return line


def _build_causal_feedback(
    actor_id: str, actor_name: str, action: str, target_id: str, target_name: str,
    my_deltas: dict[str, float], target_deltas: dict[str, float],
    auto_deltas: dict[str, float], event_history: list[dict],
    round_number: int, name_to_id: dict[str, str],
) -> str:
    """构建多段落叙事化因果反馈：自身效应 / 目标影响 / 连锁反应 / 后续反应。"""
    # 修复（P2）：下划线前缀键是内部交互标记（如 _intel_exposed），不是真实
    # 指标——旧版原样渲染进反馈文本，把内部实现泄漏进决策 LLM prompt。
    my_deltas = {k: v for k, v in (my_deltas or {}).items() if not k.startswith("_")}
    target_deltas = {k: v for k, v in (target_deltas or {}).items() if not k.startswith("_")}
    auto_deltas = {k: v for k, v in (auto_deltas or {}).items() if not k.startswith("_")}
    parts: list[str] = []
    # 自身效应
    if my_deltas:
        items = []
        for k, v in my_deltas.items():
            label = _mn(k, k)
            desc = _delta_desc(v)
            items.append(f"{label}{desc}{_delta_dir(v)}({v:+.0f})")
        if items:
            parts.append("自身 — " + "，".join(items[:4]))
    # 目标影响：只给方向、不给精确数值——行动者只能"估计"自己行动对目标的
    # 效果（类似战场损伤评估），不能实时看到对方真实状态变化。精确数值是
    # 全知视角，会绕过信息差机制（回归测试 test_causal_feedback_blurs_target 守着）
    if target_id and target_id != actor_id and target_deltas:
        downs = [k for k, v in target_deltas.items() if v < 0]
        if downs:
            labels = "、".join(_mn(k, k) for k in downs[:3])
            parts.append(f"对{target_name} — 你的行动似乎削弱了TA的{labels}（基于有限观察的估计）")
    # 连锁反应（auto effects）
    if auto_deltas:
        items = []
        for k, v in auto_deltas.items():
            label = _mn(k, k)
            items.append(f"{label}{_delta_dir(v)}({v:+.0f})")
        if items:
            parts.append("连锁反应 — " + "，".join(items[:3]))
    # 后续反应：从同一轮 event_history 中提取他人对 actor 或 target 的回应
    reactions = _extract_reactions(actor_name, target_name, event_history, round_number, name_to_id)
    if reactions:
        parts.append("后续反应 — " + reactions)
    if not parts:
        return f"你的 {action} 已执行（本轮无显著数值变化）"
    return "## 上轮回顾\n" + "\n".join(f"  • {p}" for p in parts)


def _extract_reactions(
    actor_name: str, target_name: str, event_history: list[dict],
    round_number: int, name_to_id: dict[str, str],
) -> str:
    """从当前轮事件历史中提取他人对 actor/target 的回应。

    P1 修复：可见性过滤——旧版不看 visibility/participants：非参与者的
    私密事件被原样渲染进行为者的因果反馈（反馈进决策 prompt，等于私密
    事件经 LLM 上下文泄漏给无关方）。观察者即 actor（反馈接收者），
    非公开事件经 _event_visible_to 过滤。
    """
    observer_id = (name_to_id or {}).get(actor_name, "")
    reacting: list[str] = []
    target_events = [e for e in event_history
                     if e.get("round") == round_number
                     and e.get("agent_name", "") not in (actor_name, "")
                     and _event_visible_to(e, observer_id, actor_name)]
    for e in target_events[-6:]:
        name = e.get("agent_name", "?")
        content = (e.get("content", "") or "")[:50]
        if name == target_name:
            reacting.append(f"{name}{content[:40]}")
        elif target_name in content:
            reacting.append(f"{name}回应{target_name}: {content[:35]}")
    if not reacting:
        return ""
    return "；".join(reacting[:4])


# ── 信息传播：信任度驱动延迟/失真 ──

def _compute_delay(trust: float, max_delay: int = 4) -> int:
    """trust ∈ [-5, +5] → delay ∈ [max_delay, 0]（线性）。"""
    if trust >= 4.0:
        return 0
    normalized = max(0.0, (4.0 - trust) / 9.0)
    return max(0, round(normalized * max_delay))


def _compute_distortion(trust: float) -> float:
    """trust ∈ [-5, +5] → distortion ∈ [0.0, 0.30]。"""
    if trust >= 4.0:
        return 0.0
    normalized = max(0.0, (4.0 - trust) / 9.0)
    return normalized * 0.30


def _distort_event_content(content_raw: str, distortion: float) -> str:
    """对事件内容施加数值模糊：低失真保留结构改区间、高失真用定性描述。"""
    if distortion < 0.05 or not content_raw:
        return content_raw
    import re as _re
    parts = _re.findall(r'((?:[\u4e00-\u9fff]|\w)+(?:[+-]\d+(?:\.\d+)?))', content_raw)
    if not parts or distortion >= 0.25:
        # 高失真：去掉所有精确数值，用定性词替换
        return _re.sub(r'[+-]?\d+(?:\.\d+)?', '?', content_raw)
    result = content_raw
    for tok in parts:
        m = _re.match(r'(.*?)([+-]\d+(?:\.\d+)?)', tok)
        if m:
            prefix = m.group(1)
            val = float(m.group(2))
            spread = abs(val) * distortion
            lo, hi = round(val - spread), round(val + spread)
            if lo == hi:
                replacement = f"{prefix}{val:+.0f}"
            else:
                replacement = f"{prefix}约{lo}~{hi}"
            result = result.replace(tok, replacement, 1)
    return result


class ConnectionFailureError(Exception):
    """连接故障导致推演中断（含原文，供界面日志展示）。"""
    pass


_ACTION_PROMPT = """你是一个推演模拟中的智能体。根据你的角色设定和当前世界状态，决定你的下一步行动。

## 你的固定人格（基于原文）
$persona

## 你的背景
$background

## 你的目标
$goals

## 当前轮次
第 $round_number 轮

## 近期模拟动态事件（重要！以下是其他角色刚刚做过的事）
$dynamic_memory

## 你的原著背景参考（仅供参考）
$static_knowledge

## 近期世界缓存
$recent_events

## 行动规则
- 行动必须与你的人格一致，禁止做出与人格矛盾的决策
- 不得重复近期动态事件中你已做过的相同行动（如果有）
- observe 仅在没有明确威胁且局势不明时才使用——如核心目标未达成，应选择低风险主动行动而非观察
- 行动内容必须是该角色在现实中可能采取的具体措施（30-100字）
- 若你的行动属隐蔽性质（秘密接触/情报渗透/暗中施压等），在输出 JSON 中加 "visibility": "private"——该行动仅你与对象可见；公开行动无需填写此字段

## 正确示例
{"action": "compete", "target": "竞品X", "content": "A公司宣布旗舰产品全系降价8%，同时开放核心设施给第三方合作伙伴，以价格优势和生态扩张挤压对手利润空间——这一举动与其'成本控制优先'的策略一脉相承。"}
{"action": "collaborate", "target": "合作伙伴Y", "content": "B公司利用盟友的成熟渠道网络，以'轻资产协同'模式迅速建立海外售后体系，规避区域性贸易壁垒的直接冲击。"}

## 错误示例（禁止）
{"action": "observe", "target": "", "content": "观察市场变化。"}  ← 核心目标未达成时使用observe
{"action": "compete", "target": "某国", "content": "公司继续加大研发投入，提升竞争力。"}  ← 模糊、模板化、无具体行动

## 输出 JSON — 选择一种行动
{
  "action": "initiate|respond|collaborate|compete|observe",
  "target": "目标实体名或留空",
  "content": "行动内容 (30-100字)"
}

只返回 JSON，不要解释。"""


# 关系→盟友/对手的关键词启发式（中英），用于从 Kuzu RELATES 关系反哺决策与信任。
_REL_ALLY_KW = ("盟", "同盟", "结盟", "联盟", "支持", "合作", "友", "部下", "下属",
                "效忠", "追随", "援助", "联合", "拉拢", "伙伴", "携手", "团结", "盟友",
                "ally", "allied", "support", "friend", "cooperat",
                "subordinate", "loyal", "partner", "aid")
_REL_FOE_KW = ("敌", "对立", "对抗", "对手", "竞争", "冲突", "背叛", "仇", "攻击",
               "威胁", "制裁", "封锁", "遏制", "打压", "矛盾", "施压", "挑战", "争夺",
               "rival", "enemy", "hostil", "oppos", "compet", "conflict",
               "betray", "threat", "sanction", "blockade", "contain", "attack")

# 元指令模式：LLM 偶尔把 prompt 中的约束（"禁止/不应/不得…"）当作准则回吐，需在写入前丢弃。
# （顶部已 import re，此处不再重复导入——原 mid-file `import re as _re` 触发 E402）
_META_INSTRUCTION_RE = re.compile(r'^(禁止|不应|不得|必须|应该|不要|请勿|严禁|不得)')
# 准则截断护栏：模型输出被截断时剥除的悬挂尾部标点（"补给优先，"→"补给优先"）。
# 半截准则若原样进入人格 prompt 会被每轮消费（实测"[人格演化] 以色列 新增准则:
# 补给优先，"——逗号结尾即模型截断信号）。尾部标点不承载准则语义，剥除安全。
_RULE_DANGLING_TAIL = "，、；：,.;:。！？!?  "
# 准则限长：各通道 prompt 规格为单行短句（≤15-25 字），60 字已是宽限上限；
# 超限多为关思考后的格式违规回吐（实测 internal 通道回吐 "**准则：…**\n\n理由：…200字"
# ——整段 markdown 入人格 prompt 每轮消费，行为锚点失效）。
_RULE_MAX_LEN = 60
_RULE_LABEL_RE = re.compile(r"^(新准则|行为准则|准则)\s*[:：]\s*")


def _sanitize_rule_text(text: str) -> str:
    """准则文本护栏：markdown 剥除 → 取首个非空行 → 标签剥除 → 限长 → 尾标点剥除。

    剥除后不足 2 字由调用方按无调整处理。限长优先在句读处截断（避免半截
    准则语义尽失），无句读则硬截。
    """
    t = (text or "").strip()
    # markdown 强调符/行内代码剥除（关思考后模型偶发回吐 **粗体**）
    t = t.replace("**", "").replace("`", "")
    # 多行回吐只取首个非空行（准则规格：一行短句）
    for line in t.splitlines():
        line = line.strip()
        if line:
            t = line
            break
    # "准则：" 类标签剥除
    t = _RULE_LABEL_RE.sub("", t).strip()
    # 限长：优先在句读处截断
    if len(t) > _RULE_MAX_LEN:
        cut = t[:_RULE_MAX_LEN]
        for p in "。！？!?；;":
            idx = cut.rfind(p)
            if idx >= _RULE_MAX_LEN // 2:
                cut = cut[:idx + 1]
                break
        else:
            cut = cut.rstrip(_RULE_DANGLING_TAIL)
        t = cut
    return t.rstrip(_RULE_DANGLING_TAIL)


class SimulationEngine:
    """多智能体并行模拟引擎 — 双路语义记忆。

    决策上下文优先级:
      1. 动态事件表 (sqlite-vec deduction_events) — 模拟中生成的事件, 语义检索
      2. 静态原文表 (sqlite-vec deduction_chunks) — 原著背景, 语义检索
      3. 近期缓存 (event_history[-5:]) — 最近 5 条全局事件
      4. 智能体自身设定 (persona / background / goals)
    """

    def __init__(
        self,
        agents: list[DeductionAgentProfile],
        graph: DeductionGraphStore,
        total_rounds: int = 10,
        log_fn: Callable[[str, str], None] | None = None,
        preprocessor: DeductionPreprocessor | None = None,
        chat_fn: Any = None,
        pre_goals: list[str] | None = None,
        *,
        seed: int | None = None,
        temperature: float = 0.7,
        persist_events: bool = True,
        max_concurrent: int | None = None,
        rule_engine: Any = None,
        states: dict[str, Any] | None = None,
        enable_narrate: bool = True,
        env: dict[str, str] | None = None,
        enable_multi_action: bool = False,
        max_actions: int = 3,
        cancel_event: Any = None,
        algorithm_modules: list | None = None,
        fsm_override_store: dict | None = None,
        per_agent_goals: dict[str, list[str]] | None = None,
    ) -> None:
        self.agents = agents
        self.graph = graph
        self._name_to_id: dict[str, str] = {a.name: a.entity_id for a in agents}
        self.total_rounds = total_rounds
        self._log = log_fn or (lambda p, m: None)
        self._event_history: list[dict[str, Any]] = []
        self._preprocessor = preprocessor
        self._chat_fn = chat_fn
        self._immutable_goals: list[str] = list(pre_goals or [])
        # 实体级不可变目标覆盖 {entity_id: [goals]}：优化器把方案 directive
        # 只注入"己方"实体，防止对手智能体获知策略污染方案对比
        self._per_agent_goals: dict[str, list[str]] = dict(per_agent_goals or {})
        self._cancel = cancel_event
        # 蒙特卡洛隔离与可控性参数
        self._persist_events = persist_events
        self._temperature = temperature
        self._rng = random.Random(seed)
        # 空间初始化种子：与 _rng 同源但独立流——同一推演 seed 必须产生相同的
        # 初始空间散布（旧版 numpy RNG 无种子，distance_to_enemy 等空间语义不可复现）
        self._seed = seed
        # 修复（P3）：str 种子（如会话 id）经 int() 会直接崩溃（ValueError/
        # TypeError）。现归一化：int 直通；str 先试 int()（数字字符串），失败则
        # 用稳定 crc32（与 orchestrator 种子口径同源，跨重启可复现）；None→系统随机。
        if seed is None:
            self._spatial_seed = random.SystemRandom().getrandbits(31)
        elif isinstance(seed, int):
            self._spatial_seed = seed & 0x7FFFFFFF
        else:
            try:
                self._spatial_seed = int(seed) & 0x7FFFFFFF
            except (TypeError, ValueError):
                self._spatial_seed = zlib.crc32(str(seed).encode("utf-8")) & 0x7FFFFFFF
        # ── D4: 二阶复盘数据结构（必须实例级初始化！）──
        # 旧版定义为类级可变属性 + hasattr 守卫：hasattr 沿实例→类链查找，
        # 类属性存在时守卫恒为假 → 所有 SimulationEngine 实例共享同一 dict，
        # 优化器 M×N 并行 run 与主会话的纠错队列/事件分类日志互相串写，
        # 隔离承诺被打破。现改为 __init__ 无条件实例级初始化。
        self._pending_corrections: dict[str, list] = {}
        self._event_category_log: dict[str, dict] = {}
        self._reflection_baselines: dict[str, dict[str, float]] = {}
        # 修复（第二轮审计）：指标告急反思冷却记录（agent_id → 触发轮号）
        # 修复（反思闸门补遗）：指标告急冷却记录改为每指标独立
        # {agent_id: {metric: round}}——旧版每 agent 共享一个时间戳：
        # 指标 A 告急触发反思后，3 轮冷却窗口内新出现的指标 B 危机会被
        # A 的冷却挡掉（新危机等旧危机冷却=耽误事）。现各指标冷却互不干扰，
        # 首次告急仍立即触发（缺省 -10）。
        self._last_metric_alert_round: dict[str, dict[str, int]] = {}
        # P1 修复：模式预警（反思闸门条件6）按类别冷却记录 {agent_id: {类别: 轮号}}
        # ——同类别每 5 轮至多触发一次战略反思，防同一模式每轮烧 token
        self._last_pattern_alert_round: dict[str, dict[str, int]] = {}
        # 反思轮间隔初始化：改用已播种的 self._rng（旧版用未播种全局 random，
        # 跨重启不可复现）
        self._last_reflection_round_n: dict[str, int] = {
            a.entity_id: self._rng.randint(0, 2) for a in agents
        }
        # 量化模式参数（rule_engine 非空即进入量化模式）
        self._rule_engine = rule_engine
        self._states: dict[str, Any] = states or {}
        self._quantified = rule_engine is not None
        self._enable_narrate = enable_narrate
        self._env = env
        self._enable_multi_action = enable_multi_action
        self._max_actions = max(1, int(max_actions))
        self._algorithm_modules: list = algorithm_modules or []
        self._fsm_override_store: dict = fsm_override_store if fsm_override_store is not None else {}
        # 叙事模式环境变量：舆论/抗议/媒体/国际压力/社会分裂（仅叙事模式使用）
        self._narrative_env: dict[str, float] = {
            "舆论风向": 50.0,    # 0=批判 50=中性 100=支持
            "抗议规模": 0.0,     # 0=无 50=局部 100=全城
            "媒体关注": 20.0,    # 0=无人 50=全国 100=全球
            "国际压力": 10.0,    # 0=无视 50=关注 100=干预
            "社会分裂": 30.0,    # 0=团结 50=分歧 100=对立
        }
        self._spatial_state = None   # cached SpatialState, updated after each module run
        from strategy_forge.core.providers import registry as _reg

        self._max_concurrent = (
            max_concurrent if max_concurrent is not None
            else _reg.max_concurrent
        )

        # ── 前瞻规划：Rollout 模式 ──
        self._enable_rollout: bool = False
        self._baseline_decisions: dict[str, dict[str, Any]] = {}

        # ── 信息传播：每 agent 的知识队列 ──
        self._agent_knowledge: dict[str, list[dict[str, Any]]] = {}
        # ── 谍报：每 agent 对特定目标的信息优势 ──
        self._intel_bonuses: dict[str, dict[str, float]] = {}  # {source_id: {target_name: bonus}}
        # ── 人格动态化：每 agent 的反思轮次追踪 ──
        self._personality_log: list[dict[str, Any]] = []  # [{round, agent, old_extra, new_extra}]
        # ── 心智理论：每 agent 对目标角色的认知判断 ──
        self._target_models: dict[str, dict[str, str]] = {}
        # ── 待处理的关系变化目标（供 ToM 更新，跨同步/异步边界传递）──
        self._pending_tom_updates: dict[str, list[str]] = {}

        from .strategic_reasoner import StrategicReasoner
        self.reasoner = StrategicReasoner(
            candidate_count=_reg.candidate_count,
            preprocessor=preprocessor,
            chat_fn=chat_fn,
            immutable_goals=self._immutable_goals,
            temperature=temperature,
            enable_multi_action=self._enable_multi_action,
            max_actions=self._max_actions,
            per_agent_goals=self._per_agent_goals,
        )

        # A. 关系反哺：开局一次性从 Kuzu 预取盟友/对手并播种信任(关系在一次推演内静态)
        self._rel_context: dict[str, dict] = {}
        self._build_relationship_context()
        seeded = sum(1 for v in self._rel_context.values() if v["summary"])

        # ── B. 补全：无图谱关系的 agent 用 polarization 自动划分敌友 ──
        self._seed_polarization_relations(seeded)

    @staticmethod
    def _classify_relation(relation: str) -> str:
        r = (relation or "").lower()
        if any(k in r for k in _REL_FOE_KW):
            return "foe"
        if any(k in r for k in _REL_ALLY_KW):
            return "ally"
        return "neutral"

    def _build_relationship_context(self) -> None:
        """开局一次性从 Kuzu 预取各 agent 的盟友/对手(关系静态)，缓存并播种信任矩阵。

        顺序执行(非并发)，规避 Kuzu 单连接线程安全问题；运行中只读缓存，
        不在并发 decide() 里查图。量化经 relationship_context 注入 Prompt，
        定性额外经 seed_trust 影响打分/信任摘要。
        """
        if self.graph is None:
            self._log("simulation", "关系反哺跳过: self.graph is None (图数据库未初始化)")
            return
        if not self.agents:
            self._log("simulation", "关系反哺跳过: self.agents 为空")
            return
        self._log("simulation", f"关系反哺开始: {len(self.agents)} 个智能体, 图状态={self.graph is not None}")
        total_neighbors = 0
        for a in self.agents:
            allies: list[str] = []
            foes: list[str] = []
            try:
                data = self.graph.get_entity_neighbors(a.entity_id, max_depth=1)
            except Exception as e:
                logger.debug("[Simulator] 关系预取失败 %s (%s): %s", a.name, a.entity_id, e)
                continue
            nebs = data.get("neighbors", [])
            total_neighbors += len(nebs)
            for nb in nebs:
                nm = nb.get("name", "")
                if not nm or nm == a.name:
                    continue
                kind = self._classify_relation(nb.get("relation", ""))
                if kind == "ally" and nm not in allies:
                    allies.append(nm)
                elif kind == "foe" and nm not in foes:
                    foes.append(nm)
            parts = []
            if allies:
                parts.append("盟友: " + "、".join(allies[:6]))
            if foes:
                parts.append("对手: " + "、".join(foes[:6]))
            self._rel_context[a.entity_id] = {
                "allies": allies, "opponents": foes, "summary": "；".join(parts)}
            if allies or foes:
                self.reasoner.seed_trust(a.entity_id, allies, foes)
            if nebs:
                rel_types = list({nb.get("relation","?") for nb in nebs})
                self._log("simulation", f"  {a.name}: {len(nebs)} 邻居, 关系类型={rel_types}, 盟友={len(allies)}, 对手={len(foes)}")
        self._log("simulation",
                  f"关系反哺概况: 全图 {total_neighbors} 条邻居边")
        seeded = sum(1 for v in self._rel_context.values() if v["summary"])
        if seeded:
            self._log("simulation", f"关系反哺：{seeded} 个智能体注入图谱盟友/对手并播种信任")

    def _seed_polarization_relations(self, graph_seeded: int) -> None:
        """对无图谱关系的 agent，按 polarization 指标自动划分敌友。

        此方法独立于 K-Graph，即使 graph=None 也会执行。
        """
        for a in self.agents:
            if self._rel_context.get(a.entity_id, {}).get("summary"):
                continue
            state = self._states.get(a.entity_id)
            if state is None:
                continue
            polar = state.metrics.get("polarization", 0)
            allies: list[str] = []
            foes: list[str] = []
            for other in self.agents:
                if other.entity_id == a.entity_id:
                    continue
                other_st = self._states.get(other.entity_id)
                if other_st is None:
                    continue
                other_polar = other_st.metrics.get("polarization", 0)
                if abs(polar) < 0.5 and abs(other_polar) < 0.5:
                    continue
                if (polar > 0 and other_polar > 0) or (polar < 0 and other_polar < 0):
                    allies.append(other.name)
                elif (polar * other_polar) < 0:
                    foes.append(other.name)
            if allies or foes:
                parts = []
                if allies:
                    parts.append("盟友: " + "、".join(allies[:6]))
                if foes:
                    parts.append("对手: " + "、".join(foes[:6]))
                self._rel_context[a.entity_id] = {
                    "allies": allies, "opponents": foes,
                    "summary": "；".join(parts)}
                self.reasoner.seed_trust(a.entity_id, allies, foes)
        post_seeded = sum(1 for v in self._rel_context.values() if v["summary"])
        if post_seeded > graph_seeded:
            self._log("simulation",
                       f"极化补全：{post_seeded - graph_seeded} 个智能体通过 polarization 自动划分敌友")

    def _augment_recall_query(self, base: str, entity_id: str) -> str:
        """④ 关系邻居增强召回：把 Kuzu 盟友/对手名拼进动态事件召回 query，聚焦相关事件。

        默认关（FORGE_RECALL_REL_BOOST=0）时直接返回 base，行为与现状逐字一致。
        """
        from strategy_forge.core.config import config
        from strategy_forge.core.providers import registry as _reg
        if not _reg.recall_rel_boost:
            return base
        rel = self._rel_context.get(entity_id, {}) or {}
        names: list[str] = []
        cap = max(0, config.deduction_recall_rel_max)
        for n in (list(rel.get("allies", [])) + list(rel.get("opponents", []))):
            if n and n not in names:
                names.append(n)
            if len(names) >= cap:
                break
        return (base + " " + " ".join(names)).strip() if names else base

    def get_state(self) -> dict[str, Any]:
        """导出暂态快照供暂停时持久化。

        修复（P2 快照补全）：旧版只存事件/情报/人格等"内容态"，漏掉决定
        推演可复现性的"机制态"——_rng 流状态、FSM 跨轮 blob、空间状态、
        rollout 基线、行动去重提示。恢复后这些全部重置 → 同一 session 的
        推演在暂停恢复后行为突变，"可复现推演"承诺不成立。现全部补齐。
        """
        # _rng 流状态：JSON 化（tuple→list；gauss_next 为 None 或 float）
        try:
            _rs = self._rng.getstate()
            rng_state: dict[str, Any] = {
                "version": int(_rs[0]),
                "internal": [int(x) for x in _rs[1]],
                "gauss_next": float(_rs[2]) if _rs[2] is not None else None,
            }
        except Exception:
            rng_state = None
        # 空间状态：numpy 数组 → 嵌套 list（恢复时重建 SpatialState）
        sp_raw: dict[str, Any] | None = None
        sp = getattr(self, "_spatial_state", None)
        if sp is not None:
            sp_raw = {}
            for fname in ("positions", "velocities", "masses", "radii", "forces"):
                arr = getattr(sp, fname, None)
                if arr is not None:
                    with contextlib.suppress(Exception):
                        sp_raw[fname] = np.asarray(arr).tolist()
        return {
            # 修复（P2）：内存上限 200 → 快照全量保存（旧版 [-100:] 恢复即永久丢一半）
            "_event_history": list(self._event_history[-200:]),
            "_narrative_env": dict(getattr(self, "_narrative_env", {})),
            # 修复（第二轮审计）：内存上限 500（L2355 截断）——快照旧版只存
            # 200 → 暂停恢复后永久丢失最近 300 条知识队列。对齐 500。
            "_agent_knowledge": {k: [dict(e) for e in v[-500:]]
                                 for k, v in getattr(self, "_agent_knowledge", {}).items()},
            "_intel_bonuses": {k: dict(v) for k, v in
                               getattr(self, "_intel_bonuses", {}).items()},
            "_personality_log": list(getattr(self, "_personality_log", [])),
            "_character_journal": {k: list(v) for k, v in
                                  getattr(self, "_character_journal", {}).items()},
            "_reflection_baselines": {k: dict(v) for k, v in
                                      getattr(self, "_reflection_baselines", {}).items()},
            "_env_snapshots": {k: [dict(s) for s in v]
                               for k, v in getattr(self, "_env_snapshots", {}).items()},
            "_last_reflection_round_n": dict(getattr(self, "_last_reflection_round_n", {})),
            "_last_metric_alert_round": {k: dict(v) for k, v in
                                         (getattr(self, "_last_metric_alert_round", {}) or {}).items()
                                         if isinstance(v, dict)},
            "_last_pattern_alert_round": {k: dict(v) for k, v in
                                          (getattr(self, "_last_pattern_alert_round", {}) or {}).items()
                                          if isinstance(v, dict)},
            "_last_round_outcomes": dict(getattr(self, "_last_round_outcomes", {})),
            "_prev_rel_map": {k: {"allies": list(v.get("allies", [])),
                                  "opponents": list(v.get("opponents", []))}
                              for k, v in getattr(self, "_prev_rel_map", {}).items()},
            "_rule_registry": {a.entity_id: [dict(r) for r in getattr(a, "_rule_registry", [])]
                               for a in self.agents},
            "_target_models": {k: dict(v) for k, v in getattr(self, "_target_models", {}).items()},
            # ── 以下为快照补全新增 ──
            "_rng_state": rng_state,
            # FSM 跨轮状态四件套（blob 已按 entity_id 键化，JSON 安全）
            "_fsm_state_blob": getattr(self, "_last_fsm_state_blob", None),
            "_fsm_states_map": dict(getattr(self, "_last_fsm_states_map", {}) or {}),
            "_fsm_actions_map": {k: dict(v) for k, v in
                                 (getattr(self, "_last_fsm_actions_map", {}) or {}).items()},
            "_fsm_command_states": sorted(getattr(self, "_last_fsm_command_states", set()) or set()),
            "_spatial_state": sp_raw,
            "_spatial_seed": int(getattr(self, "_spatial_seed", 0) or 0),
            # rollout 前瞻基线
            "_enable_rollout": bool(getattr(self, "_enable_rollout", False)),
            "_baseline_decisions": {k: dict(v) for k, v in
                                    getattr(self, "_baseline_decisions", {}).items()
                                    if isinstance(v, dict)},
            # 行动去重提示（reasoner 持有，跨轮防重复同一动作）
            "_recent_actions": {k: list(v) for k, v in
                                getattr(self.reasoner, "_recent_actions", {}).items()},
            "_recent_action_types": {k: list(v) for k, v in
                                     getattr(self.reasoner, "_recent_action_types", {}).items()},
            # ToM 待处理更新（跨同步/异步边界传递，暂停时可能非空）
            "_pending_tom_updates": {k: list(v) for k, v in
                                     getattr(self, "_pending_tom_updates", {}).items()},
            # ── 修复（第二轮审计）：补漏三块机制态 ──
            # 旧版缺失 → 暂停/恢复后：D4 冷静纠错丢失冲动快照（_pending_corrections）、
            # D5 事件分类历史清零（_event_category_log）、智能体间信任关系
            # 全部重置（reasoner._trust_matrix）。恢复后行为突变且不可察觉。
            "_pending_corrections": {k: [dict(e) for e in v if isinstance(e, dict)]
                                     for k, v in getattr(self, "_pending_corrections", {}).items()
                                     if isinstance(v, list)},
            "_event_category_log": {k: {c: [dict(e) for e in lst if isinstance(e, dict)]
                                        for c, lst in v.items() if isinstance(lst, list)}
                                    for k, v in getattr(self, "_event_category_log", {}).items()
                                    if isinstance(v, dict)},
            "_trust_matrix": {k: dict(v) for k, v in
                              getattr(self.reasoner, "_trust_matrix", {}).items()
                              if isinstance(v, dict)},
        }

    def restore_state(self, saved: dict[str, Any]) -> None:
        """从暂停快照恢复暂态。"""
        self._event_history = saved.get("_event_history", [])
        self._narrative_env = saved.get("_narrative_env",
                                         getattr(self, "_narrative_env", {}))
        self._agent_knowledge = saved.get("_agent_knowledge", {})
        self._intel_bonuses = saved.get("_intel_bonuses", {})
        self._personality_log = saved.get("_personality_log", [])
        self._character_journal = saved.get("_character_journal", {})
        self._reflection_baselines = saved.get("_reflection_baselines", {})
        self._env_snapshots = saved.get("_env_snapshots", {})
        self._last_reflection_round_n = saved.get("_last_reflection_round_n", {})
        # 旧快照兼容：旧版 _last_metric_alert_round 为 {agent: int}（每 agent
        # 共享冷却），新版为 {agent: {metric: int}}（每指标独立）。恢复时把
        # 遗留 int 值归一为空 dict——代价仅是恢复后首次告急多触发一次反思
        # （无害），好过结构不匹配导致后续 .get(m) 崩溃。
        self._last_metric_alert_round = {
            k: (dict(v) if isinstance(v, dict) else {})
            for k, v in (saved.get("_last_metric_alert_round") or {}).items()
        }
        # P1 修复：模式预警按类别冷却的恢复（旧快照缺失视为空 dict——
        # 代价仅是恢复后模式预警可能多触发一次，无害）
        self._last_pattern_alert_round = {
            k: (dict(v) if isinstance(v, dict) else {})
            for k, v in (saved.get("_last_pattern_alert_round") or {}).items()
        }
        self._last_round_outcomes = saved.get("_last_round_outcomes", {})
        self._prev_rel_map = saved.get("_prev_rel_map", {})
        # 恢复规则注册表（含同步影子）
        registry = saved.get("_rule_registry", {})
        for a in self.agents:
            a._rule_registry = [dict(r) for r in registry.get(a.entity_id, [])]
            self._rebuild_shadow(a)
        self._target_models = saved.get("_target_models", {})

        # ── 以下为快照补全新增（缺失时静默跳过，兼容旧快照）──
        rng_state = saved.get("_rng_state")
        if isinstance(rng_state, dict) and rng_state.get("internal"):
            try:
                # JSON 把 tuple 转成 list → setstate 要求 tuple，显式还原
                self._rng.setstate((int(rng_state.get("version", 3)),
                                    tuple(rng_state["internal"]),
                                    rng_state.get("gauss_next")))
            except (TypeError, ValueError) as e:
                logger.warning("[Simulator] RNG 状态恢复失败（继续用新种子流）: %s", e)
        blob = saved.get("_fsm_state_blob")
        if isinstance(blob, dict) and blob:
            self._last_fsm_state_blob = blob
        fsm_states = saved.get("_fsm_states_map")
        if isinstance(fsm_states, dict):
            self._last_fsm_states_map = {k: str(v) for k, v in fsm_states.items()}
        fsm_actions = saved.get("_fsm_actions_map")
        if isinstance(fsm_actions, dict):
            self._last_fsm_actions_map = {k: dict(v) for k, v in fsm_actions.items()
                                          if isinstance(v, dict)}
        fsm_cmd = saved.get("_fsm_command_states")
        if isinstance(fsm_cmd, list):
            self._last_fsm_command_states = {str(c) for c in fsm_cmd}
        sp_raw = saved.get("_spatial_state")
        if isinstance(sp_raw, dict) and sp_raw:
            try:
                from strategy_forge.algorithms.base import SpatialState
                sp = SpatialState()
                for fname in ("positions", "velocities", "masses", "radii", "forces"):
                    arr = sp_raw.get(fname)
                    if arr is not None:
                        setattr(sp, fname, np.array(arr, dtype=np.float64))
                self._spatial_state = sp
            except Exception as e:
                logger.warning("[Simulator] 空间状态恢复失败（下轮重新初始化）: %s", e)
        seed_saved = saved.get("_spatial_seed")
        if isinstance(seed_saved, int) and seed_saved > 0:
            # 仅在原种子有效时覆盖（0/负数视为无种子，保持构造期值）
            self._spatial_seed = seed_saved
        self._enable_rollout = bool(saved.get("_enable_rollout", False))
        baseline = saved.get("_baseline_decisions")
        if isinstance(baseline, dict):
            self._baseline_decisions = {k: dict(v) for k, v in baseline.items()
                                        if isinstance(v, dict)}
        ra = saved.get("_recent_actions")
        if isinstance(ra, dict):
            # reasoner 侧用 defaultdict(list) 且直接 [] 访问——必须保持类型
            from collections import defaultdict as _dd
            self.reasoner._recent_actions = _dd(
                list, {k: [str(x) for x in v] for k, v in ra.items() if isinstance(v, list)})
        rat = saved.get("_recent_action_types")
        if isinstance(rat, dict):
            from collections import defaultdict as _dd
            self.reasoner._recent_action_types = _dd(
                list, {k: [str(x) for x in v] for k, v in rat.items() if isinstance(v, list)})
        tom = saved.get("_pending_tom_updates")
        if isinstance(tom, dict):
            self._pending_tom_updates = {k: [str(x) for x in v]
                                         for k, v in tom.items() if isinstance(v, list)}

        # ── 修复（第二轮审计）：快照补全三块的恢复侧（缺失时静默跳过，兼容旧快照）──
        pc = saved.get("_pending_corrections")
        if isinstance(pc, dict):
            self._pending_corrections = {k: [dict(e) for e in v if isinstance(e, dict)]
                                         for k, v in pc.items() if isinstance(v, list)}
        ecl = saved.get("_event_category_log")
        if isinstance(ecl, dict):
            self._event_category_log = {k: {c: [dict(e) for e in lst if isinstance(e, dict)]
                                            for c, lst in v.items() if isinstance(lst, list)}
                                        for k, v in ecl.items() if isinstance(v, dict)}
        tm = saved.get("_trust_matrix")
        if isinstance(tm, dict):
            # reasoner 侧用嵌套 defaultdict 且 record_interaction 直接 [] 访问
            # ——必须保持类型，否则新 source 键 KeyError
            from collections import defaultdict as _dd
            restored_tm = _dd(lambda: _dd(float))
            for src, targets in tm.items():
                if not isinstance(targets, dict):
                    continue
                for tgt, val in targets.items():
                    try:
                        restored_tm[src][str(tgt)] = float(val)
                    except (TypeError, ValueError):
                        continue
            self.reasoner._trust_matrix = restored_tm


    # ── 用户强制 override ──
    def _pop_override(self, agent: Any) -> dict | None:
        """取出并消费该 agent 的强制动作（按名称或 entity_id 匹配）。remaining 归零即删除。"""
        store = self._fsm_override_store
        if not store:
            return None
        key = None
        for k in (agent.name, agent.entity_id):
            if k in store:
                key = k
                break
        if key is None:
            return None
        ov = store[key]
        # 修复（第二轮审计）：记录原 store 键——取消轮回退时需要原样归还
        # （store 键可能是 agent 名称而非 entity_id，无法事后反推）。
        # P2 修复：键随返回 dict 携带（见下），不再污染 store 条目本身。
        try:
            remaining = int(ov.get("remaining", 1))
        except (TypeError, ValueError):
            remaining = 1
        remaining -= 1
        if remaining <= 0:
            store.pop(key, None)
        else:
            ov["remaining"] = remaining
        return {
            "action_type": str(ov.get("action_type", "observe")),
            "intensity": float(ov.get("intensity", 0.6)),
            "target": str(ov.get("target", "") or ""),
            "rationale": f"[用户强制] {ov.get('action_type', 'observe')}"
                         + (f" → {ov.get('target')}" if ov.get("target") else ""),
            # P2 修复：携带原 store 键与弹出后剩余次数——取消轮回退路径据此
            # 原样归还 override（旧版返回 dict 不带键，只能拿 actor_id 猜：
            # store 键是 agent 名称时误放 entity_id 下，且 remaining 恒重建为 1）
            "_ov_store_key": key,
            "_ov_remaining": remaining,
        }

    def _describe_fsm_action(self, agent: Any, state: str, action_type: str) -> str:
        """FSM 确定性动作的数据差异化描述：突出该体当前最危险的受阈值约束指标。"""
        st = self._states.get(agent.entity_id) if self._quantified else None
        thresholds = self._rule_engine.thresholds() if self._rule_engine is not None else {}
        if st is not None and thresholds:
            worst_metric, worst_ratio, worst_val, worst_thr = None, None, None, None
            for m, thr in thresholds.items():
                try:
                    thr_f = float(thr)
                    val = float(st.get_metric(m))
                except (TypeError, ValueError):
                    continue
                ratio = val / thr_f if thr_f > 0 else val
                if worst_ratio is None or ratio < worst_ratio:
                    worst_metric, worst_ratio, worst_val, worst_thr = m, ratio, val, thr_f
            if worst_metric is not None:
                tag = "告急" if worst_val <= worst_thr * 1.2 else "偏紧"
                return f"{action_type}（{worst_metric}={worst_val:.0f}{tag}，阈值{worst_thr:.0f}｜{state}）"
        return f"{action_type}（{state}）"

    async def _shared_dual_recall(
        self, agent: DeductionAgentProfile,
        recall_top_k: int | None = None,
        recall_chars: int | None = None,
    ) -> tuple[str, str]:
        """共享双路向量库召回：Path A 静态原著 + Path B 动态事件。
        叙事和量化模式统一调用本方法，消除 ~40 行重复代码。
        """
        from strategy_forge.core.config import config as _cfg
        from strategy_forge.core.providers import registry as _reg
        rk = recall_top_k or _reg.retrieve_top_k
        rc = recall_chars or 300
        pp = self._preprocessor
        static_text, dynamic_text = "", ""
        if pp is not None and getattr(pp, "result", None):
            try:
                frags = await asyncio.to_thread(
                    pp.retrieve_for_entity, agent.name, rk,
                    {agent.name} if agent.name else None)
                if frags:
                    static_text = "\n---\n".join(f[:600] for f in frags[:rk])[:rc]
            except Exception as e:
                logger.warning("[Simulator] 静态召回失败 %s: %s", agent.name, e)
        if self._persist_events and pp is not None:
            try:
                aliases: set[str] = set()
                if getattr(pp, "result", None):
                    aliases = set(pp.result.high_freq_entities.get(agent.name, set()))
                    aliases.update(pp.result.low_freq_entities.get(agent.name, set()))
                query = (agent.name + " " + " ".join(aliases - {agent.name})).strip()
                query = self._augment_recall_query(query, agent.entity_id)
                frags = await asyncio.to_thread(
                    pp.retrieve_dynamic_events, query, rk,
                    _cfg.deduction_similarity_threshold, agent.name)
                if frags:
                    dynamic_text = "\n---\n".join(frags[:rk])[:rc]
            except Exception as e:
                logger.warning("[Simulator] 动态召回失败 %s: %s", agent.name, e)
        elif not self._persist_events:
            # 蒙特卡洛隔离模式的内存召回：同样走可见性判定——旧版按名字
            # 子串匹配，他人私密事件提到该 agent 即泄漏（与向量库路径
            # 的 observer 过滤对齐）
            mem = [e for e in self._event_history[-20:]
                   if e.get("agent") == agent.entity_id
                   or _event_visible_to(e, agent.entity_id, agent.name)]
            if mem:
                dynamic_text = "\n".join(f"- {e.get('content', '')[:80]}" for e in mem[-3:])
        return static_text or "无特定背景", dynamic_text or "无近期模拟事件"

    # ── 事件驱动反思：触发规则（纯关键词匹配，0 LLM 成本）──
    _TRIGGER_RULES: dict[str, list[str]] = {
        # 军事冲突
        "遭攻击": ["遭到攻击", "被袭击", "被入侵", "被轰炸", "受到打击", "遭到空袭",
                   "被伏击", "被围困", "防线被突破", "阵地失守"],
        # 战败
        "战败": ["战败", "溃败", "大败", "撤退", "失守", "全军覆没",
                 "损失惨重", "伤亡巨大", "被歼灭", "败退"],
        # 主动战争
        "开战": ["开战", "宣战", "发动攻击", "入侵", "进攻", "突袭",
                 "空袭", "打击", "轰炸", "出兵"],
        # 外交背叛
        "遭背叛": ["背叛", "被出卖", "被欺骗", "被利用", "背信弃义",
                   "违约", "撕毁协议", "毁约", "背弃承诺", "倒戈",
                   "投敌", "叛变", "内奸", "间谍", "两面三刀"],
        # 断交/关系恶化
        "关系恶化": ["断交", "断绝关系", "撕毁条约", "退出联盟", "关系破裂",
                     "分道扬镳", "决裂", "反目成仇", "盟友倒向敌方"],
        # 战略重大失败
        "重大失败": ["失败", "未能", "功亏一篑", "计划落空", "无功而返",
                     "重大失误", "战略失误", "判断错误", "失策", "功败垂成",
                     "未达预期", "空手而归", "无法达成", "受阻"],
        # 意外（负面）
        "意外转折": ["意外", "突然", "出乎意料", "措手不及", "始料未及",
                     "突发", "变故", "晴天霹雳", "逆转", "翻盘",
                     "意外失败", "出人意料"],
        # 被制裁/封锁
        "遭制裁": ["被制裁", "被封锁", "被禁运", "被冻结资产", "被列入黑名单",
                   "被孤立", "被排挤", "被切断", "被禁", "受限",
                   "被遏制", "被围堵"],
        # 资源危机
        "资源危机": ["资源枯竭", "粮草不足", "资金断裂", "供应中断", "物资匮乏",
                     "能源危机", "断供", "储备耗尽", "入不敷出", "弹尽粮绝"],
        # 内部动荡
        "内乱": ["政变", "内乱", "叛乱", "分裂", "内讧", "哗变",
                 "抗议", "暴动", "暗杀", "刺杀", "内部分裂",
                 "权力斗争", "派系冲突", "民怨沸腾"],
        # 情报相关
        "情报泄露": ["情报泄露", "秘密暴露", "被发现", "暴露", "泄密",
                     "走漏风声", "被识破", "被揭穿", "阴谋败露"],
        # 联盟变化
        "联盟变动": ["结盟", "结为新盟友", "缔结同盟", "联手", "联合",
                     "瓦解联盟", "盟友倒戈", "投靠", "投诚", "归附"],
        # 意外成功（正面触发反思）
        "意外成功": ["意外成功", "大获全胜", "超出预期", "意外收获", "重大突破",
                     "不战而胜", "意外得利", "趁火打劫得手"],
        # 被威胁/勒索
        "被胁迫": ["被威胁", "被勒索", "被要挟", "被逼无奈", "被迫让步",
                   "身不由己", "受制于人", "被裹挟"],
        # 舆论/声誉
        "声誉危机": ["舆论压力", "声誉受损", "形象崩塌", "被谴责", "被孤立",
                     "信任危机", "信用崩塌", "名誉扫地", "千夫所指"],
    }

    def _has_trigger_event(self, action) -> tuple[str, str, int] | None:
        """检测 action 是否包含触发反思的关键事件。返回 (类别, 匹配词, 严重度1-4) 或 None。"""
        content = getattr(action, "content", "") or ""
        action_type = getattr(action, "action_type", "") or ""
        text = f"{action_type} {content}"
        for category, keywords in self._TRIGGER_RULES.items():
            for kw in keywords:
                if kw in text:
                    severity = self._get_severity(category)
                    return category, kw, severity
        return None

    @staticmethod
    def _get_severity(category: str) -> int:
        """D3: 事件权重分级。1=轻度 2=中度 3=重度 4=灾难。"""
        _heavy = {"遭攻击", "战败", "开战", "遭背叛", "关系恶化", "被胁迫", "内乱"}
        _medium = {"遭制裁", "资源危机", "情报泄露", "重大失败", "声誉危机"}
        _light = {"意外转折", "联盟变动", "意外成功"}
        if category in _heavy:
            return 3
        if category in _medium:
            return 2
        if category in _light:
            return 1
        return 1

    # ── D4: 二阶复盘数据结构 ──
    # 注意：_pending_corrections / _event_category_log / _reflection_baselines /
    # _last_reflection_round_n 一律在 __init__ 中做**实例级**初始化，
    # 禁止在此定义类级可变默认值（会让所有实例共享同一对象，且使 hasattr
    # 懒初始化守卫恒失效）。旧版的 _rule_history/_strategy_depth 为零读写死
    # 属性，已删除。

    # ── D1-D4 多模式 Prompt 模板 ──
    _PROMPT_EMOTIONAL = """你是 {name} 的本能反应层。刚刚经历了：{trigger_summary}
这是人类的即时情绪反应——允许短期偏激，允许防卫过当，允许非理性。

## 你的核心人格（不可撼动）
{persona}

## 触发事件内容
{action_content}

## 近期经历
{recent_events}

## 输出
一行代表人遭遇此类事件时本能情绪反应的准则（≤15字）。
示例："被背叛后复仇心压倒一切" "遭受攻击后全面戒备"
只输出准则本身。"""

    _PROMPT_STRATEGIC = """你是 {name} 的理性分析层。基于长期数据趋势，做全局战略判断。

## 核心人格
{persona}

## 当前宏观环境（0-100）
{env_stats}

## 近期变化趋势
{delta_summary}

## 多轮环境趋势
{trend_data}

## 现有准则
{current_rules}

## 输出
一行基于长期趋势的战略修正准则（≤20字），保持理性和远见。
示例："资源持续下滑应收缩防线保核心区"
只输出准则本身，如果当前战略正确输出"无需调整"。"""

    _PROMPT_DEEP = """你是 {name} 的深度战略重构层。{severity_label} 事件触发了你的全盘重思。

## 核心人格（不可撼动）
{persona}

## 触发事件
{trigger_summary}

## 近期全部经历
{recent_events}

## 现有准则（将被替换）
{current_rules}

## 历史同类经历
{history_patterns}

## 任务
这次打击极其严重——你需要生成一条根本性的新战略准则（≤25字），用于完全替代旧准则。
这条准则必须是经历过重大打击后产生的深层次策略转变。
示例："永不以信任作为博弈筹码" "在确保绝对实力前停止一切冒险扩张"
只输出准则本身。"""

    _PROMPT_RECONSTRUCT = """你是 {name} 的价值观重构层。毁灭级事件彻底瓦解了你的旧世界观。

## 仅存的核心人格
{persona}

## 毁灭级事件
{trigger_summary}

## 近期全部经历
{recent_events}

## 历史伤痛
{history_patterns}

## 旧准则（全部作废）
{current_rules}

## 任务
输出一条全新的、从根本上重构你行为方式的准则（≤30字）。
这不应该是对旧准则的修补——而是彻底的范式转变。
示例："从多边协作彻底转向自给自足的孤立主义" "放弃一切外交幻想，武力是唯一语言"
只输出准则本身。"""

    _PROMPT_INTERNAL = """你是 {name} 的自我审视层。当前一切平稳——但你需要主动检查。

## 核心人格
{persona}

## 现有准则
{current_rules}

## 近期行动
{recent_events}

## 历史遭遇模式
{history_patterns}

## 任务
查看过去的重复遭遇，判断是否有战略盲点需要一条新准则来覆盖。
如果现有准则已覆盖所有模式 → "无需调整"。如果发现脆弱点 → 输出新准则（≤20字）。
示例："警惕信任被反复利用" "在对方示弱时核查动机"
只输出准则或"无需调整"。"""

    _PROMPT_RETROSPECT = """你是 {name} 的纠错层。定期回溯你的全部行为准则，结合历史遭遇和近期事件清理过时项。

## 历史遭遇模式
{history_patterns}

## 近期自身事件
{recent_events}

## 现有准则
{current_rules}

## 判断标准
- 局势已变→准则过时→删除
- 过于极端→需要缓和→标记修正
- 曾因冲动产生→冷静后不适用→删除
- 历史模式显示同类问题未再出现→该应对准则可删除
- 近期事件表明某准则还在发挥作用→保留

## 输出
每行一个操作：
  删除：<准则原文>
  修正：<旧准则> → <新准则>
无变化输出"无需调整"。"""

    # ── 量化模式专用 Prompt 模板 ──
    _QPROMPT_EMOTIONAL = """你是 {name} 的本能反应层。你的核心指标正在急剧恶化。

## 核心人格（不可撼动）
{persona}

## 当前告急指标
{critical_metrics}

## 近期趋势
{recent_trends}

## 指标可行性约束（硬性）
- 准则必须与当前指标可行空间一致：若 strength/supply/energy_resource 等已归零或枯竭，禁止输出「全面动员/核威慑/全域进攻/大规模战争」等需要高强度资源支撑的准则，应改为收缩/谈判/自保/求和等可行策略。
- 只有相关指标充裕时，才可输出高强度对抗类准则。

## 任务
输出一行≤15字的本能应激准则（允许激进、防卫过当、非理性）。
只输出准则本身。"""

    _QPROMPT_STRATEGIC = """你是 {name} 的理性分析层。基于量化指标趋势做全局判断。

## 核心人格
{persona}

## 当前指标状态
{metric_status}

## 趋势分析
{trend_summary}

## 现有准则
{current_rules}

## 指标可行性约束（硬性）
- 准则必须与当前指标可行空间一致：若 strength/supply/energy_resource 等已归零或枯竭，禁止输出「全面动员/核威慑/全域进攻」等需要高强度资源支撑的准则，应改为收缩/谈判/自保等可行策略。

## 任务
输出一行≤20字的战略修正准则。如果当前战略正确输出"无需调整"。
只输出准则本身。"""

    _QPROMPT_DEEP = """你是 {name} 的深度重构层。多个核心指标同时告急，触发全盘重思。

## 核心人格（不可撼动）
{persona}

## 告急指标详情
{critical_metrics}

## 现有准则（将被替换）
{current_rules}

## 指标可行性约束（硬性）
- 准则必须与当前指标可行空间一致：若 strength/supply/energy_resource 等已归零或枯竭，禁止输出「全面动员/核威慑/全域进攻」等需要高强度资源支撑的准则。

## 任务
输出一条≤25字的根本性新准则，完全替代旧准则。
只输出准则本身。"""

    def _should_reflect(self, agent_id: str, round_number: int,
                         state: Any = None, rule_engine: Any = None) -> str | None:
        """共享反思闸门：环境漂移 + 关系变化 + 长期无反思保护。
        叙事和量化模式统一调用，返回触发原因或 None。
        """
        baseline = self._reflection_baselines.get(agent_id, dict(self._narrative_env))
        last_r = self._last_reflection_round_n.get(agent_id, 0)

        def _own_active_events() -> list:
            # 修复（第二轮审计）：旧版在全局最近 10 条事件内按 agent 过滤——
            # 智能体多时，该 agent 的近期行动极易被其他 agent 的事件挤出
            # 全局窗口 → 条件3/5 的"有自身素材"判据恒假，长期无反思保护与
            # 内源自省对该 agent 永不触发。现按全历史（上限 200 条）过滤后
            # 取该 agent 自己的最近 10 条主动行动。
            own = [e for e in self._event_history
                   if e.get("agent") == agent_id and e.get("action", "") != "observe"]
            return own[-10:]

        # 条件1：环境累积剧变
        total_drift = 0.0
        for k in self._narrative_env:
            delta = self._narrative_env[k] - baseline.get(k, self._narrative_env[k])
            total_drift += abs(delta)
            if abs(delta) > 5:
                return f"环境剧变({k}{delta:+.0f})"
        if total_drift > 12:
            return f"环境累计漂移({total_drift:.0f})"
        # 条件2：关系网络变化（→ 心智理论更新，非自我反思）
        prev_rels = getattr(self, "_prev_rel_map", {})
        curr_rels = self._rel_context.get(agent_id, {})
        prev_allies = set(prev_rels.get(agent_id, {}).get("allies", []))
        curr_allies = set(curr_rels.get("allies", []))
        prev_opps = set(prev_rels.get(agent_id, {}).get("opponents", []))
        curr_opps = set(curr_rels.get("opponents", []))
        if prev_allies != curr_allies or prev_opps != curr_opps:
            changed = sorted((prev_allies ^ curr_allies) | (prev_opps ^ curr_opps))
            self._pending_tom_updates[agent_id] = changed
            return "关系网络变化"
        # 条件3：长期无反思保护（超过 4 轮，但要有自身主动行动素材才触发）
        if (round_number - last_r) > 4 and len(_own_active_events()) >= 1:
            return "长期无反思保护"
        # 量化模式补充：指标告急触发反思
        if state is not None and rule_engine is not None:
            thr_map = getattr(rule_engine, "thresholds", lambda: {})()
            # 每指标独立冷却：同一指标持续告急每 3 轮至多反思一次（防同一
            # 情境反复烧 token）；但不同指标各自独立计时——新出现的危机指标
            # 立即触发，不被其他指标的冷却窗口挡掉（旧版每 agent 共享一个
            # 时间戳：指标 A 触发后指标 B 的危机会被挡 3 轮）
            alert_map = self._last_metric_alert_round.setdefault(agent_id, {})
            for m, v in getattr(state, "metrics", {}).items():
                thr = thr_map.get(m, 0)
                if thr > 0 and v <= thr * 1.3:
                    last_alert = alert_map.get(m, -10)
                    if round_number - last_alert >= 3:
                        alert_map[m] = round_number
                        return f"指标告急({m}={v:.0f},阈={thr:.0f})"
        # 条件5: 内源主动自省（每5轮，但要有足够自身素材才触发）
        if round_number > 0 and round_number % 5 == 0 and len(_own_active_events()) >= 2:
            return "内源主动自省"
        # 条件6: D5 模式累积升级——同类事件 ≥5 次触发战略反思
        # P1 修复：按类别独立冷却（≥5 轮）——旧版无冷却：类别计数一旦
        # ≥5 每轮都命中（同一模式每轮烧一次反思 token 调用，直到计数
        # 被 20 条截断挤掉才停）。首次触发仍立即生效（缺省 -10）。
        cat_log = self._event_category_log.get(agent_id, {})
        pat_map = self._last_pattern_alert_round.setdefault(agent_id, {})
        for cat, entries in cat_log.items():
            if len(entries) >= 5:
                last_p = pat_map.get(cat, -10)
                if round_number - last_p >= 5:
                    pat_map[cat] = round_number
                    return f"模式预警({cat}×{len(entries)})"
        return None

    def _append_event(self, event: dict) -> None:
        """共享事件历史追加 + 截断。"""
        self._event_history.append(event)
        if len(self._event_history) > 200:
            self._event_history = self._event_history[-200:]

    async def run_round(self, round_number: int) -> SimulationRound:
        if self._quantified:
            return await self._run_round_quantified(round_number)

        from strategy_forge.core.llm_client import DeductionLLMClient as LLMClient

        sim_round = SimulationRound(round_number=round_number)
        client = LLMClient()

        ordered = list(self.agents)
        self._rng.shuffle(ordered)

        if self._cancel is not None and self._cancel.is_set():
            raise _PhaseCancelledError()

        async def process_agent(agent: DeductionAgentProfile) -> SimulationAction | None:
            # 取信号量后再查一次取消，便于并发批内尽早短路
            if self._cancel is not None and self._cancel.is_set():
                return None
            from strategy_forge.core.llm_client import LLMConnectionError
            from strategy_forge.core.providers import registry as _reg
            fails = 0
            max_passes = max(0, _reg.retry_passes)
            while True:
                try:
                    return await self._agent_decide(client, agent, round_number)
                except LLMConnectionError as e:
                    fails += 1
                    if fails > max_passes:
                        raise
                    delay = min(60.0, 5.0 * (2 ** (fails - 1)))
                    self._log("simulation", f"{agent.name} LLM 连接失败({fails}/{max_passes+1})，{delay:.0f}s 后重试… | {e.endpoint}: {e.cause}")
                    await asyncio.sleep(delay)

        # P1 修复：决策 gather 前快照 reasoner 可变态——reason() 写
        # _recent_actions（去重历史）、record_interaction() 写 _trust_matrix
        # （信任矩阵）。下方连接故障/取消 raise 时本轮决策整体丢弃，若不回滚，
        # 被丢弃轮的"幽灵动作"会污染后续轮次的去重打分与信任演化。
        from collections import defaultdict as _dd_snap
        _snap_recent = {k: list(v) for k, v in self.reasoner._recent_actions.items()}
        _snap_trust = {k: dict(v) for k, v in self.reasoner._trust_matrix.items()}

        def _rollback_reasoner_state() -> None:
            _r = self.reasoner
            _r._recent_actions = _dd_snap(list, {k: list(v) for k, v in _snap_recent.items()})
            _tm = _dd_snap(lambda: _dd_snap(float))
            for _src, _tgts in _snap_trust.items():
                for _tgt, _val in _tgts.items():
                    _tm[_src][_tgt] = _val
            _r._trust_matrix = _tm

        # 并发决策（上限 = FORGE_MAX_CONCURRENT），随后按 ordered 原序回填以保持确定性
        results = await asyncio.gather(
            *(process_agent(agent) for agent in ordered), return_exceptions=True)
        conn_fails = sum(1 for r in results if isinstance(r, LLMConnectionError))
        if conn_fails > 0:
            from strategy_forge.core.providers import registry as _reg
            ratio = conn_fails / max(1, len(ordered))
            if ratio >= _reg.sim_fail_threshold:
                first = next((r for r in results if isinstance(r, LLMConnectionError)), None)
                _rollback_reasoner_state()
                raise ConnectionFailureError(str(first) if first else f"连接故障：{conn_fails}/{len(ordered)} agent 无法连接 LLM")
        # 修复（第二轮审计）：取消轮不提交——取消发生在决策 gather 之后时，
        # 旧版仍把已完成 agent 的动作写入事件历史/图谱/向量库（不可逆落盘）
        # 并正常返回该轮 → "半提交轮"污染后续轮次与报告。现立即 raise，
        # 本轮决策整体丢弃，状态不动，暂停快照保持轮前状态。
        if self._cancel is not None and self._cancel.is_set():
            _rollback_reasoner_state()
            raise _PhaseCancelledError()
        for agent, action in zip(ordered, results, strict=False):
            if isinstance(action, BaseException):
                self._log("simulation", f"agent {agent.name} 决策失败: {action}")
                continue
            if action is not None:
                sim_round.actions.append(action)
                _actor_name = getattr(
                    next((a for a in self.agents if a.entity_id == action.agent_id), None),
                    "name", action.agent_id[:8])
                # 可见性解析：决策 LLM 的显式声明优先（语义级），关键词兜底
                from .narrative_actions import resolve_visibility
                _secret = resolve_visibility(
                    action.action_type, action.content,
                    (action.metadata or {}).get("visibility")) == "private"
                _participants = "|".join(filter(None, [
                    _actor_name, action.agent_id, str(action.target_id or "")]))
                self._append_event({
                    "agent": action.agent_id,
                    "agent_name": _actor_name,
                    "action": action.action_type,
                    "content": action.content,
                    "round": round_number,
                    "timestamp": action.timestamp,
                    "visibility": "private" if _secret else "public",
                    "participants": _participants,
                })

        # Write round events to Kuzu graph + sqlite-vec dynamic event table
        # 蒙特卡洛隔离模式 (persist_events=False): 不落盘、不写向量库，仅保留内存事件历史，
        # 保证 M×N 次模拟相互隔离、可并发，且不污染主会话数据。
        if self._persist_events:
            for action in sim_round.actions:
                event_id = f"evt-{uuid.uuid4().hex[:8]}"
                self.graph.add_event(
                    event_id, action.content[:200], action.action_type,
                    action.timestamp, action.agent_id,
                )
                self.graph.add_acted(action.agent_id, event_id, action.action_type, action.timestamp)

                # ★ 动态事件写入向量库 (下一轮决策即可语义召回)
                if self._preprocessor is not None:
                    try:
                        from .narrative_actions import resolve_visibility as _rv
                        _sec = _rv(action.action_type, action.content,
                                   (action.metadata or {}).get("visibility")) == "private"
                        _an = getattr(
                            next((a for a in self.agents if a.entity_id == action.agent_id), None),
                            "name", action.agent_id[:8])
                        # 修复（A5）：add_event_memory 内含同步 HTTP 嵌入调用
                        # （_sync_embed_single，timeout=60s）+ 向量库写入，直接在
                        # 事件循环上执行会阻塞所有并发智能体协程。offload 到线程池。
                        # 事件在"下一轮"决策才被召回，无同轮内顺序依赖，并发安全。
                        await asyncio.to_thread(
                            self._preprocessor.add_event_memory,
                            content=action.content,
                            agent_id=action.agent_id,
                            round_number=round_number,
                            event_type=action.action_type,
                            visibility="private" if _sec else "public",
                            participants="|".join(filter(None, [
                                _an, action.agent_id, str(action.target_id or "")])),
                        )
                    except Exception as e:
                        logger.warning("[Simulator] Event memory write failed for %s: %s",
                                     action.agent_id, e)

        # ── 事件驱动反思：初始化基础设施 + 检测关键事件 ──
        # 正常路径已在 __init__ 实例级初始化；此处懒兜底仅服务于
        # SimulationEngine.__new__ 白盒构造（绕过 __init__）的历史用法。
        if not hasattr(self, "_reflection_baselines"):
            self._reflection_baselines = {}
            self._last_reflection_round_n = {}
            import random as _random
            for agent in self.agents:
                self._last_reflection_round_n[agent.entity_id] = _random.randint(0, 2)
        if not hasattr(self, "_pending_corrections"):
            self._pending_corrections = {}
        if not hasattr(self, "_event_category_log"):
            self._event_category_log = {}

        from strategy_forge.core.llm_client import DeductionLLMClient as LLMClient
        _erc = LLMClient()
        for action in sim_round.actions:
            trigger = self._has_trigger_event(action)
            if trigger:
                category, keyword, severity = trigger
                agent = next((a for a in self.agents if a.entity_id == action.agent_id), None)
                if agent:
                    eid = agent.entity_id
                    last_r = self._last_reflection_round_n.get(eid, 0)
                    if round_number - last_r < 1:
                        continue
                    content = getattr(action, "content", "")[:200]
                    # D1: 情绪应激反思
                    rule_added = await self._reflect_narrative(
                        agent, round_number, _erc, mode="emotional",
                        trigger_category=category, trigger_keyword=keyword,
                        action_content=content, severity=severity)
                    # P1 修复：反思冷却时间戳无论是否产出新准则都更新——旧版
                    # 只在 rule_added 时更新：LLM 解析失败/"无需调整" → 冷却
                    # 不置位 → 同一触发次轮再次命中（反思风暴，每轮为同一
                    # 触发白烧一次 token 调用）。
                    self._last_reflection_round_n[eid] = round_number
                    # 基线随"无需调整"一并前移（同共享闸门注：已审视并作出
                    # 判断，防持续漂移每轮重触发）
                    self._reflection_baselines[eid] = dict(self._narrative_env)
                    if rule_added:
                        # D4: 存入快照供下轮冷静纠错
                        self._pending_corrections.setdefault(eid, []).append({
                            "round": round_number, "rounds_ago": 1,
                            "raw_rule": agent.system_prompt_extra.split("；")[-1]
                            if agent.system_prompt_extra else "",
                            "trigger": f"{category}({keyword})",
                        })
                    # D5: 记录到历史分类日志
                    self._log_category_event(eid, category, round_number,
                                              action.content)
                    self._log("simulation",
                        f"[事件反思-D1] {agent.name}: {category}({keyword}) severity={severity} → "
                        f"{'新增准则' if rule_added else '无需调整'} (R{round_number})")
                    # D3: L3+ 重度事件 → 深度/价值观重构反思
                    if severity >= 3 and rule_added:
                        deep_mode = "reconstruct" if severity >= 4 else "deep"
                        depth_label = "重构" if severity >= 4 else "深度"
                        await self._reflect_narrative(
                            agent, round_number, _erc, mode=deep_mode,
                            trigger_category=category, trigger_keyword=keyword,
                            action_content=content, severity=severity)
                        self._log("simulation",
                            f"[事件反思-D3{depth_label}] {agent.name}: severity={severity} (R{round_number})")

        # ── 叙事模式环境评估（每轮最多 3 个 Agent 抽样）──
        await self._assess_env_impact(sim_round, round_number)

        # ── 环境自然衰减──
        for key in self._narrative_env:
            self._narrative_env[key] = max(0.0, min(100.0,
                round(self._narrative_env[key] * 0.95, 1)))

        # ── 情绪准则衰减 ──
        self._decay_rules(round_number)

        # ── 共享反思闸门（叙事模式调用 _reflect_narrative）──
        if not hasattr(self, "_reflection_baselines"):
            self._reflection_baselines: dict[str, dict[str, float]] = {}
            self._last_reflection_round_n: dict[str, int] = {}
            import random as _random
            for agent in self.agents:
                self._last_reflection_round_n[agent.entity_id] = _random.randint(0, 2)

        from strategy_forge.core.llm_client import DeductionLLMClient as LLMClient
        from strategy_forge.core.providers import registry as _reg
        _rc = LLMClient()
        _max_conc = max(1, _reg.max_concurrent)
        _sem = asyncio.Semaphore(_max_conc)

        # ── D4-phase2: 并行纠错 ──
        async def _correct_one(eid: str, remaining: list, agent, snapshots) -> None:
            async with _sem:
                for snap in snapshots:
                    if round_number - snap["round"] >= 1:
                        corrected = await self._reflect_correct(agent, snap, round_number, _rc)
                        if corrected:
                            self._replace_rule(agent, snap["raw_rule"], corrected)
                            self._log("simulation",
                                f"[D4纠错] {agent.name}: {snap['trigger']} 冲动准则已修正 (R{round_number})")
                    else:
                        remaining.append(snap)
                if remaining:
                    self._pending_corrections[eid] = remaining
                else:
                    self._pending_corrections.pop(eid, None)

        d4_tasks = []
        for eid, snapshots in list(self._pending_corrections.items()):
            agent = next((a for a in self.agents if a.entity_id == eid), None)
            if agent:
                remaining: list = []
                d4_tasks.append(_correct_one(eid, remaining, agent, snapshots))
        if d4_tasks:
            await asyncio.gather(*d4_tasks)

        # ── 主要反思循环：并行 ──
        async def _reflect_one(agent) -> None:
            async with _sem:
                eid = agent.entity_id
                reason = self._should_reflect(eid, round_number)
                if not reason:
                    return
                if reason == "关系网络变化":
                    await self._handle_relationship_change(agent, round_number, _rc)
                    return
                if "内源" in reason:
                    rule_added = await self._reflect_narrative(agent, round_number, _rc, mode="internal")
                    tag = "[内源自省]"
                elif "环境" in reason or "累计" in reason or "模式" in reason:
                    rule_added = await self._reflect_narrative(agent, round_number, _rc, mode="strategic")
                    tag = "[D2数值复盘]" if "模式" not in reason else "[模式预警]"
                else:
                    rule_added = await self._reflect_narrative(agent, round_number, _rc)
                    tag = "[反思]"
                # P1 修复：同 D1 处——无论是否产出新准则都更新反思冷却
                self._last_reflection_round_n[eid] = round_number
                # 基线随"无需调整"一并前移（同量化路径注：防持续漂移每轮
                # 重触发条件1 的反思风暴）
                self._reflection_baselines[eid] = dict(self._narrative_env)
                self._log("simulation",
                    f"{tag} {agent.name}: {reason} → "
                    f"{'新增准则' if rule_added else '无需调整'} (R{round_number})")

        reflect_tasks = [_reflect_one(a) for a in self.agents]
        await asyncio.gather(*reflect_tasks)

        # D2 趋势：记录本轮环境快照
        for a in self.agents:
            self._record_env_snapshot(a.entity_id, round_number)

        # ── D6.2: 并行回溯悔悟 ──
        if round_number > 0 and round_number % 5 == 0:
            async def _retrospect_one(agent) -> None:
                async with _sem:
                    await self._reflect_retrospect(agent, round_number, _rc)
            retro_tasks = [_retrospect_one(a) for a in self.agents]
            await asyncio.gather(*retro_tasks)

        # 保存本轮关系网络快照供下轮对比
        if not hasattr(self, "_prev_rel_map"):
            self._prev_rel_map: dict = {}
        for eid, ctx in self._rel_context.items():
            self._prev_rel_map[eid] = {
                "allies": list(ctx.get("allies", [])),
                "opponents": list(ctx.get("opponents", [])),
            }

        # ── 叙事模式态势快照（供前端 dashboard tab 使用）──
        sim_round.state_delta["snapshot"] = {
            "round": round_number,
            "entity_count": len(self.agents),
            "_thresholds": {},  # 空阈值避免前端判定全部"已淘汰"
            "entities": [
                {"name": a.name, "alive": True}
                for a in self.agents
            ],
            "recent": [
                {"agent": e.get("agent_name", ""), "action": e.get("action", ""),
                 "content": e.get("content", "")[:80], "round": e.get("round", 0)}
                for e in self._event_history[-8:]
            ],
        }

        return sim_round

    async def _reflect_narrative(
        self, agent: DeductionAgentProfile, round_number: int, client: Any,
        mode: str = "default",
        trigger_category: str = "", trigger_keyword: str = "",
        action_content: str = "", severity: int = 1,
    ) -> bool:
        """叙事模式人格反思。mode: default/emotional/strategic/deep/internal。
        返回 True=新增规则，False=无需调整。"""
        from strategy_forge.core.llm_client import Message

        from ._utils import extract_text

        my_events = [
            e for e in self._event_history[-30:]
            if e.get("agent") == agent.entity_id or e.get("agent_name") == agent.name
        ]
        if not my_events:
            # observe 型 agent 无事件记录 → 基于环境状态构建反思上下文
            env_state = "\n".join(
                f"- {k}: {v:.0f}" for k, v in self._narrative_env.items())
            events_text = (
                f"（你在本轮未采取行动，处于观察状态）\n"
                f"当前环境状态：\n{env_state}"
            )
        else:
            events_text = "\n".join(
                f"- [R{e.get('round','?')}] {e.get('content','')[:100]}"
                for e in my_events[-15:]
            )
        # ── 模版路由：根据不同反思维度选择 prompt 和参数 ──
        history_patterns = self._get_history_patterns(agent.entity_id)
        current_rules = agent.system_prompt_extra or "（无）"
        env_stats = "\n".join(f"- {k}: {v:.0f}" for k, v in self._narrative_env.items())
        persona = agent.persona or "（无）"

        if mode == "emotional":
            prompt = self._PROMPT_EMOTIONAL.format(
                name=agent.name, persona=persona,
                trigger_summary=f"{trigger_category}({trigger_keyword})",
                action_content=action_content[:200],
                recent_events=events_text,
            )
            _mt = 80
        elif mode == "strategic":
            baseline = self._reflection_baselines.get(agent.entity_id, dict(self._narrative_env))
            deltas = []
            for k in self._narrative_env:
                d = self._narrative_env[k] - baseline.get(k, self._narrative_env[k])
                deltas.append(f"- {k}: {d:+.0f}")
            # D2 增强：最近3轮环境趋势
            trend_text = self._build_env_trend(agent.entity_id)
            prompt = self._PROMPT_STRATEGIC.format(
                name=agent.name, persona=persona,
                env_stats=env_stats, delta_summary="\n".join(deltas),
                current_rules=current_rules,
                trend_data=trend_text,
            )
            _mt = 120
        elif mode in ("deep", "reconstruct"):
            sev_label = {3: "重度—格局级", 4: "灾难—价值观重构级"}.get(severity, "重度")
            template = self._PROMPT_RECONSTRUCT if mode == "reconstruct" else self._PROMPT_DEEP
            prompt = template.format(
                name=agent.name, persona=persona,
                severity_label=sev_label,
                trigger_summary=f"{trigger_category}({trigger_keyword})",
                current_rules=current_rules,
                history_patterns=history_patterns or "首次遭遇此类事件",
                recent_events=events_text,
            )
            _mt = 250 if severity == 3 else 400
        elif mode == "internal":
            prompt = self._PROMPT_INTERNAL.format(
                name=agent.name, persona=persona,
                current_rules=current_rules,
                recent_events=events_text,
                history_patterns=history_patterns or "首次自省",
            )
            _mt = 120
        else:
            prompt = (
            f"你是 {agent.name} 的潜意识。回顾你近期的行动经历，"
            f"判断你的性格是否需要微调。\n\n"
            f"## 你的核心人格（不可改动）\n{agent.persona or '（无）'}\n\n"
            f"## 你现有的行为准则\n{agent.system_prompt_extra or '（无，完全依据核心人格）'}\n\n"
            f"## 近期行动经历\n{events_text}\n\n"
            f"## 任务\n"
            f"根据以上经历，判断是否需要添加一条新的行为准则（或修正旧准则），"
            f"使你的行为更符合当前的处境。\n"
            f"【重要】你的人格核心不可动摇，新准则只能是对核心人格的策略性微调，"
            f"禁止产生与核心人格根本矛盾的方向性反转。\n"
            f"【重要】新准则必须由上方「近期行动经历」中的某条具体经历直接引出，"
            f"禁止脱离经历凭空生成；准则应符合现实中该处境下真实的人会有的心理变化。\n"
            f"- 输出格式：一行简短中文准则（20字以内），直接陈述。\n"
            f"- 如果当前人格已足够应对，输出\"无需调整\"。\n"
            f"- 仅添加/修正，不删除原有准则。最多保留3条准则，超限时替换最旧的一条。\n"
            f"- 示例：\"遭受背叛后更谨慎选择盟友\" \"危急时刻敢于孤注一掷\"\n"
            f"- 何时输出\"无需调整\"：近期经历与人格一致、现有准则已覆盖行为模式\n"
            f"- 如果本轮经历了重要的人际承诺、债务或背叛，另起一行输出：\n"
            f"  记忆：向[某角色]承诺/欠/被[具体事件]\n"
            f"  没有重要人际事件则省略此行。\n"
            f"\n只输出准则本身或\"无需调整\"，不要解释。"
        )
            _mt = 80
        try:
            resp = await client.chat(
                [Message(role="user", content=prompt)],
                # 空值纪律（关思考后合规偏差修复）：无 CoT 的模型有"总要产出点
                # 什么"倾向，产出率从 27% 翻转 100%——3 个准则槽位每轮轮转，
                # 行为锚点失去跨轮连续性（D4 纠错 churn 连带上升）。硬判据把
                # "无需调整"从兜底选项提为默认选项。
                # emotional/deep/reconstruct 模板本身要求必产出（本能应激/
                # 价值观重构），不适用闸门，维持原 system。
                system=(
                    "你是潜意识分析师。仅当新准则会改变该角色未来多轮的"
                    "长期最优行为时才输出准则；影响仅限当下、或与现有准则"
                    "重复、或不确定时，一律只输出'无需调整'。"
                ) if mode not in ("emotional", "deep", "reconstruct") else
                "你是潜意识分析师，输出简短行为准则或'无需调整'。",
                temperature=0.3 if mode != "emotional" else 0.5,
                max_tokens=_mt,
                # 辅助微调用（≤400 字准则输出，护栏齐全）：强制关思考，
                # 推理模型 CoT 时延远超质量收益（详见 llm_client.chat.thinking）
                thinking=False,
            )
            text = extract_text(resp).strip()
            if not text:
                return False
            # 提取私人记忆行（"记忆：..."），与人格准则分离处理
            if "记忆：" in text:
                parts = text.split("记忆：", 1)
                rule_text = parts[0].strip()
                mem_text = parts[1].strip()[:40] if len(parts) > 1 else ""
                if mem_text:
                    if not hasattr(self, "_character_journal"):
                        self._character_journal: dict[str, list[str]] = {}
                    self._character_journal.setdefault(agent.entity_id, []).append(
                        f"R{round_number}: {mem_text}")
                    if len(self._character_journal[agent.entity_id]) > 5:
                        self._character_journal[agent.entity_id] = \
                            self._character_journal[agent.entity_id][-5:]
                text = rule_text
            if not text or "无需调整" in text or len(text) < 2:
                return False
            # 截断护栏：悬挂尾标点剥除；剥后不足 2 字按无调整（防半截准则入库）
            text = _sanitize_rule_text(text)
            if len(text) < 2:
                return False
            if _META_INSTRUCTION_RE.match(text):
                return False  # 元指令回吐（"禁止/不应…"），不作为准则存库
            old_extra = agent.system_prompt_extra
            _src_map = {"emotional": "emotional", "deep": "deep", "reconstruct": "deep",
                        "internal": "internal"}
            _source = _src_map.get(mode, "strategic")
            added = self._append_rule(agent, text, _source, round_number,
                                      charge=(1.0 if _source == "emotional" else 0.0),
                                      mode="narrative")
            if not added:
                return False
            self._personality_log.append({
                "round": round_number, "agent": agent.name,
                "old_extra": old_extra, "new_extra": agent.system_prompt_extra,
            })
            # P2 修复：演化日志截断——旧版无上限，长推演（多轮×多 agent）
            # 无界增长且随暂停快照原样持久化
            if len(self._personality_log) > 200:
                self._personality_log = self._personality_log[-200:]
            self._log("simulation",
                       f"[叙事人格演化] {agent.name} 新增准则[{_source}]: {text} (R{round_number})")
            return True
        except Exception as e:
            logger.debug("[Simulator] 叙事反思失败: %s", e)
            return False

    def _build_env_trend(self, agent_id: str) -> str:
        """D2 趋势：最近3轮环境快照 → 分段变化方向。"""
        snaps = getattr(self, "_env_snapshots", {}).get(agent_id, [])
        if len(snaps) < 2:
            return "（数据不足，无法生成趋势）"
        lines = []
        for i in range(1, len(snaps)):
            prev = snaps[i - 1]
            curr = snaps[i]
            # 修复（第二轮审计）：优先用快照内真实轮号（旧版无轮号，
            # 下标标签在截断/延迟记录时与真实轮次错位）
            pr, cr = prev.get("_round"), curr.get("_round")
            round_tag = f"R{pr}→R{cr}" if pr is not None and cr is not None \
                else f"R{i}→R{i+1}"
            changes = []
            for k in curr:
                if k.startswith("_"):
                    continue  # 内部元数据键（_round）不参与指标 diff
                d = curr[k] - prev.get(k, curr[k])
                if abs(d) >= 2:
                    direction = "+" if d > 0 else ""
                    changes.append(f"{k}{direction}{d:.0f}")
            if changes:
                lines.append(f"{round_tag}: {', '.join(changes)}")
        return " ｜ ".join(lines) if lines else "（无显著变化）"

    def _record_env_snapshot(self, agent_id: str, round_number: int) -> None:
        """记录当前环境快照至趋势历史（保留最近5轮）。

        修复（第二轮审计）：快照旧版不存轮号，_build_env_trend 用列表下标
        编造 "R{i}→R{i+1}"——历史截断（>5 轮）或记录起点非第 1 轮时，
        趋势段的轮号标签与真实轮次错位，LLM 把 R6 的变化读成 R1。
        现随快照存真实轮号（"_round" 键，下划线前缀避免污染指标 diff）。
        """
        if not hasattr(self, "_env_snapshots"):
            self._env_snapshots = {}
        snap = {"_round": int(round_number), **dict(self._narrative_env)}
        hist = self._env_snapshots.setdefault(agent_id, [])
        hist.append(snap)
        if len(hist) > 5:
            self._env_snapshots[agent_id] = hist[-5:]

    def _get_history_patterns(self, agent_id: str) -> str:
        """D5: 聚合历史同类事件的内容摘要，供反思层识别策略模式。
        兼容旧 int(round_number) 格式和新 {round,content} dict 格式。
        """
        log = self._event_category_log.get(agent_id, {})
        if not log:
            return ""
        patterns = []
        for cat, entries in log.items():
            if len(entries) < 2:
                continue
            recent = entries[-5:]
            samples = []
            for e in recent:
                if isinstance(e, dict):
                    c = (e.get("content") or "").strip()
                    samples.append(f"R{e.get('round','?')}:{c[:50]}" if c else f"R{e.get('round','?')}")
                else:
                    # 旧格式兼容：int(round_number)
                    samples.append(f"R{e}")
            patterns.append(f"- {cat}（共{len(entries)}次）：{' | '.join(samples)}")
        return "\n".join(patterns) if patterns else ""

    def _log_category_event(self, agent_id: str, category: str, round_number: int,
                            event_content: str = "") -> None:
        """D5: 记录触发事件类别、轮号及内容摘要，供历史模式识别。"""
        raw = (event_content or "").strip()
        if not raw:
            raw = "无详细记录"
        # 智能截断：在句号/问号/感叹号处自然断句
        if len(raw) > 100:
            raw = raw[:100]
        for sep in ("。", "！", "？"):
            idx = raw.rfind(sep, 0, 80)
            if idx > 40:
                raw = raw[:idx + 1]
                break
        entry = {"round": round_number, "content": raw[:80]}
        agent_log = self._event_category_log.setdefault(agent_id, {})
        agent_log.setdefault(category, []).append(entry)
        if len(agent_log[category]) > 20:
            agent_log[category] = agent_log[category][-20:]

    async def _reflect_correct(
        self, agent: DeductionAgentProfile, snapshot: dict,
        round_number: int, client: Any,
    ) -> str | None:
        """D4-phase2: 二阶冷静纠错。对比冲动快照，生成修正。返回修正后准则或 None。"""
        from strategy_forge.core.llm_client import Message

        from ._utils import extract_text
        my_events = [
            e for e in self._event_history[-20:]
            if e.get("agent") == agent.entity_id or e.get("agent_name") == agent.name
        ]
        events_since = "\n".join(
            f"- [R{e.get('round','?')}] {e.get('content','')[:80]}"
            for e in my_events[-8:]
        ) or "无后续事件"
        prompt = (
            f"你是 {agent.name} 的理性纠错层。{snapshot['rounds_ago']} 轮前，你因"
            f"「{snapshot['trigger']}」产生了冲动反应：\n\n"
            f"## 当时的冲动准则\n\"{snapshot['raw_rule']}\"\n\n"
            f"## 此后发生的事\n{events_since}\n\n"
            f"## 任务\n这条冲动准则在冷静后是否需要修正？如果需要，输出修正后准则（≤20字）。"
            f"如果当时判断正确无需修正，输出\"无需修正\"。\n只输出准则或\"无需修正\"。"
        )
        try:
            resp = await client.chat(
                [Message(role="user", content=prompt)],
                system="你是冷静的纠错分析师，输出修正准则或'无需修正'。",
                temperature=0.1, max_tokens=80,
                # 辅助微调用：强制关思考（同 _reflect_narrative 注）
                thinking=False,
            )
            text = extract_text(resp).strip()
            if not text or "无需修正" in text or len(text) < 2:
                return None
            return text
        except Exception as e:
            logger.debug("[Simulator] D4纠错失败: %s", e)
            return None

    async def _reflect_retrospect(
        self, agent: DeductionAgentProfile, round_number: int, client: Any,
    ) -> int:
        """D6.2: 回溯悔悟。检查当前全部准则，删除过时项。返回被删除数。"""
        self._ensure_rule_registry(agent)
        current = agent.system_prompt_extra
        if not current:
            return 0
        from strategy_forge.core.llm_client import Message

        from ._utils import extract_text
        history_patterns = self._get_history_patterns(agent.entity_id)
        # 先做效果评估：给每条准则累计 effectiveness
        for rule in agent._rule_registry:
            delta = self._evaluate_rule_effectiveness(agent.entity_id, rule, round_number)
            rule["effectiveness"] = int(rule.get("effectiveness", 0)) + delta
        # 把有效性信息注入现有准则列表
        rules_text = "\n".join(
            f"- {r.get('text','')}（验证{'有效' if r.get('effectiveness',0) > 0 else '有害' if r.get('effectiveness',0) < 0 else '未验证'}）"
            for r in agent._rule_registry
        ) or current
        # 最近自身事件上下文
        my_events = [
            e for e in self._event_history[-15:]
            if e.get("agent") == agent.entity_id or e.get("agent_name") == agent.name
        ]
        recent_context = "\n".join(
            f"- [R{e.get('round','?')}] {e.get('content','')[:60]}"
            for e in my_events[-5:]
        ) or "无近期事件"
        prompt = self._PROMPT_RETROSPECT.format(
            name=agent.name, current_rules=rules_text,
            history_patterns=history_patterns or "无历史模式记录",
            recent_events=recent_context,
        )
        try:
            resp = await client.chat(
                [Message(role="user", content=prompt)],
                system="你是准则审计师。逐条判断现有准则是否过时。",
                temperature=0.1, max_tokens=200,
                # 辅助微调用：强制关思考（同 _reflect_narrative 注）
                thinking=False,
            )
            text = extract_text(resp).strip()
            if not text or "无需调整" in text or len(text) < 2:
                return 0
            deleted = 0
            for line in text.split("\n"):
                line = line.strip()
                if line.startswith("删除：") or line.startswith("删除:"):
                    old_rule = line.split("：", 1)[-1].split(":", 1)[-1].strip()
                    if old_rule and self._remove_rule(agent, old_rule):
                        deleted += 1
                elif line.startswith("修正：") or line.startswith("修正:"):
                    mapping = line.split("：", 1)[-1].split(":", 1)[-1].strip()
                    if "→" in mapping:
                        old_str, new_str = mapping.split("→", 1)
                        old_str, new_str = old_str.strip(), new_str.strip()
                        if old_str and new_str and self._replace_rule(agent, old_str, new_str):
                            deleted += 1
            if deleted:
                self._log("simulation",
                    f"[回溯悔悟] {agent.name}: 清理了 {deleted} 条过时准则 (R{round_number})")
            return deleted
        except Exception as e:
            logger.debug("[Simulator] D6.2回溯失败: %s", e)
            return 0

    async def _assess_env_impact(self, sim_round: SimulationRound, round_number: int) -> None:
        """叙事模式环境评估：随机抽 3 个 Agent 用 LLM 评估其动作对环境的影响。"""
        if not sim_round.actions:
            return
        # P2 修复：用已播种的 self._rng 抽样——旧版全局 random 不受种子控制，
        # 同一种子的重跑/优化器对照抽样结果不可复现
        sample = sim_round.actions[:]
        self._rng.shuffle(sample)
        _max = max(3, min(len(sample), len(self.agents) // 2))
        sample = sample[:_max]

        env_state = "\n".join(
            f"- {k}: {v:.0f}" for k, v in self._narrative_env.items()
        )
        from strategy_forge.core.llm_client import DeductionLLMClient as LLMClient
        from strategy_forge.core.llm_client import Message

        from ._utils import extract_json, extract_text
        client = LLMClient()

        total_deltas: dict[str, float] = dict.fromkeys(self._narrative_env, 0.0)
        for action in sample:
            agent_name = next((a.name for a in self.agents if a.entity_id == action.agent_id), action.agent_id[:8])
            prompt = (
                f"你是环境观察者。角色「{agent_name}」执行了「{action.action_type}」：{action.content[:80]}\n\n"
                f"当前环境：\n{env_state}\n\n"
                f"评估该动作对以下 5 个环境变量的影响（每个取值 -10 到 10 的整数）：\n"
                f'{{"舆论风向": 0, "抗议规模": 0, "媒体关注": 0, "国际压力": 0, "社会分裂": 0}}\n'
                f"参考示例：\n"
                # 示例必须是合法 JSON：前导 +（如 +5）是非法数字，模型照抄示例 →
                # 引擎严格解析在 char 9 报 "Expecting value"（2026-12 E2E 实测：
                # 全部 env_impact 调用 502，预算倍增 100→200→400 三次同错）
                f"角色「X公司」发起 price_war：将全线产品降价30% → {{\"舆论风向\": 5, \"抗议规模\": 0, \"媒体关注\": 8, \"国际压力\": 0, \"社会分裂\": 0}}\n"
                f"角色「Y政客」公开指责对手通敌并展示证据 → {{\"舆论风向\": -10, \"抗议规模\": 5, \"媒体关注\": 10, \"国际压力\": 3, \"社会分裂\": 7}}\n"
                f"只输出 JSON 对象，数字不要带前导加号。"
            )
            try:
                resp = await client.chat_json(
                    [Message(role="user", content=prompt)],
                    system="你是环境观察者，评估单一动作的环境影响。只输出 JSON。",
                    schema_name="env_impact", temperature=0.2,
                    max_tokens=100,
                )
                # 修复（第二轮审计 P1）：chat_json 返回 DeductionLLMResponse
                # dataclass，旧版 extract_json(str(resp)) 解析的是 dataclass
                # repr（"DeductionLLMResponse(content='...')"）→ 恒解析失败
                # → 叙事环境变量永久惰性化（随机环境波动从未生效）。
                # 现经 extract_text 提取真实文本再解析。
                data = extract_json(extract_text(resp))
                if isinstance(data, dict):
                    for k, v in data.items():
                        if k in total_deltas:
                            delta = max(-10.0, min(10.0, float(v)))
                            total_deltas[k] += delta
            except Exception as e:
                logger.debug("[Simulator] 环境评估失败: %s", e)

        # 限幅：单轮单变量总变化不超过 ±15
        for k in total_deltas:
            clamped = max(-15.0, min(15.0, total_deltas[k] / max(1, len(sample))))
            self._narrative_env[k] = max(0.0, min(100.0,
                round(self._narrative_env[k] + clamped, 1)))

    async def _agent_decide(
        self, client: Any, agent: DeductionAgentProfile, round_number: int
    ) -> SimulationAction | None:
        from strategy_forge.core.config import config
        # ── 近期事件（可见性过滤：私密事件仅参与者可见；统一走
        # _event_visible_to 精确分词比对，防子串误中泄漏）──
        def _visible_to_agent(e: dict) -> bool:
            return _event_visible_to(e, agent.entity_id, agent.name)

        visible_history = [e for e in self._event_history if _visible_to_agent(e)]
        recent = visible_history[-max(1, config.deduction_sim_recent_events):]
        recent_text = "\n".join(
            f"- [{e.get('round', '?')}] {e.get('agent_name', e.get('agent', '?'))}: "
            f"{e.get('content', '')[:80]}"
            for e in recent
        ) or "无近期事件"
        recent_text = ("（以下是各方公开可见的行为记录，标注了行为主体——"
                       "注意区分他人行为与你自己的行动，不要把他人做过的事当成自己做过）\n"
                       + recent_text) if recent else recent_text

        # ── 三幕节拍指令 + 世界时钟（仅叙事模式）──
        stage_text = ""
        if not self._quantified and self.total_rounds > 0:
            progress = round_number / max(1, self.total_rounds)
            if self.total_rounds == 1:
                stage_hint = ("唯一轮次：请做出关键决策以推动局势发展")
            elif progress <= 0.3:
                stage_hint = ("当前为铺垫幕：自由布局，建立关系、收集信息、埋设伏笔均可，"
                              "但每轮行动都应产生新信息或新关系，不要空转。")
            elif progress <= 0.8:
                stage_hint = ("当前为对抗幕：冲突必须升级。你的行动应针对既有对手或矛盾"
                              "采取实质性动作（施压、反制、结盟、揭露），"
                              "禁止停留在观察和重复性会面。")
            else:
                stage_hint = ("当前为收束幕：兑现你此前埋下的线索和承诺，迫使关键矛盾摊牌，"
                              "禁止开启全新的支线。你的行动应直接影响最终格局。")
            days = round_number * 5
            stage_text = (f"## 推演节拍\n{stage_hint}\n"
                          f"推演内时间：约第{days}天（1轮≈5天）。保持时间逻辑一致——"
                          f"一次性事件（葬礼、发布会、签约）不应跨多轮持续存在。\n\n")

        # ── 叙事环境上下文（注入到决策 prompt 中）──
        from .narrative_actions import get_narrative_actions
        env_lines = [f"- {k}: {v:.0f}" for k, v in self._narrative_env.items()]
        env_text = "当前社会环境：\n" + "\n".join(env_lines) if not self._quantified else ""
        action_list = get_narrative_actions(agent.entity_type) if not self._quantified else []
        # P1 修复：动作目录拆为独立槽位传给 reasoner（_CANDIDATE_PROMPT
        # $action_catalog）——旧版把目录追加在事件流尾部，reasoner 500 字硬
        # 截断把第 2 轮起的目录整段截掉（候选动作脱离身份定制）。
        # _catalog_body 进槽位；_catalog_block（带标题）保留给内联兜底 prompt。
        _catalog_body = "\n".join(f"- {a}" for a in action_list) if action_list else ""
        _catalog_block = ("\n## 你可用的动作（按你的身份）\n" + _catalog_body
                          if _catalog_body else "")

        # ── 共享双路向量库召回 ──
        static_text, dynamic_text = await self._shared_dual_recall(agent)
        _tom = self._tom_context(agent.entity_id)
        if _tom:
            dynamic_text = _tom + "\n" + (dynamic_text or "")

        # ── Strategic Reasoning (primary path) ──
        context_text = recent_text
        # 注入角色私人记忆（人际承诺/债务/背叛）
        journal = getattr(self, "_character_journal", {}).get(agent.entity_id, [])
        if journal:
            context_text = "## 你的私人记忆\n" + "\n".join(f"- {j}" for j in journal) + "\n\n" + context_text
        if stage_text:
            context_text = stage_text + context_text
        if env_text:
            context_text = env_text + "\n\n" + context_text
        # P1 修复：动作目录不再追加进 context_text（改走独立槽位，见上）
        world = {"recent_events": context_text, "static_knowledge": static_text,
                  "dynamic_memory": dynamic_text,
                  "action_catalog": _catalog_body,
                  "relationship_context": self._rel_context.get(agent.entity_id, {}).get("summary", "")}

        # ── D6.3: 对手镜像博弈视角 ──
        # 认知化：只基于公开可观察信息（公开立场/公开行动）做推测——
        # 旧版渲染对方演化出的行为准则（system_prompt_extra，推演经历塑造的
        # 私有信念）+ 未过滤事件流，等于把对手内心直接摊给玩家
        if "relationship_context" in world:
            rel_ctx = self._rel_context.get(agent.entity_id, {})
            opponents = rel_ctx.get("opponents", [])
            allies = rel_ctx.get("allies", [])
            key_targets = opponents[:3] + allies[:1]  # 前3对手 + 1盟友
            if key_targets:
                mirror_parts = ["## 对手视角预判（基于你公开可得的观察进行推测——你并不真正知道对方的想法）"]
                for target_id in key_targets:
                    tgt = next((a for a in self.agents if a.entity_id == target_id), None)
                    if not tgt:
                        continue
                    tgt_events = [e for e in self._event_history[-10:]
                                  if e.get("agent") == target_id
                                  and _event_visible_to(e, agent.entity_id, agent.name)]
                    tgt_recent = "; ".join(e.get("content", "")[:50] for e in tgt_events[-3:]) or "无公开记录"
                    mirror_parts.append(
                        f"### {tgt.name}\n"
                        f"已知公开立场: {tgt.persona[:80] if tgt.persona else '未知'}\n"
                        f"近期公开行动: {tgt_recent}\n"
                        f"→ 基于以上公开信息推测：如果 {tgt.name} 推测到你的意图，TA 会如何反制？"
                    )
                # P1 修复：镜像段改走独立槽位（$mirror_context）——旧版追加在
                # recent_events 尾部，被 500 字硬截断整段截掉且挤占事件流预算。
                # mirror_parts[0] 是标题（prompt 槽位自带标题，避免重复）。
                world["mirror_context"] = "\n".join(mirror_parts[1:])
        try:
            decision = await self.reasoner.reason(agent, world, round_number, client=client)
            sel = decision.get("selected", {})
            # 决策调用异常（reasoner 已回退 observe）：写入会话日志。回退动作
            # 是正常返回值，旧版在 UI 零痕迹——Strata 400 事故中全场静默
            # observe 20+ 轮，用户无法察觉决策层已整体失效
            _llm_fail = decision.get("llm_fail")
            if _llm_fail:
                self._log("simulation",
                          f"{agent.name} 决策调用异常（已回退 observe）: {_llm_fail}")
            action_data = {"action": sel.get("action", "observe"),
                           "target": sel.get("target", ""),
                           "content": sel.get("content", f"{agent.name}观察着周围环境")}
            # Update trust matrix from selected action
            if sel.get("target"):
                self.reasoner.record_interaction(
                    agent.entity_id, sel["target"], action_data["action"], action_data["content"])
        except LLMConnectionError:
            # 连接故障直接上抛给 process_agent 的指数退避重试环；
            # 不再落入内联兜底（连接已断，兜底调用同样会失败且浪费重试周期）
            raise
        except Exception as e:
            logger.warning("[Simulator] Reasoner failed for %s, using inline prompt: %s", agent.name, e)
            # ── Fallback: inline prompt ──
            from strategy_forge.core.llm_client import Message
            system = "你是推演模拟中的角色，根据角色设定和历史事件做出合理的下一步行动。只输出 JSON。"
            messages = [Message(role="user", content=Template(_ACTION_PROMPT).substitute(
                persona=(f"{agent.persona}\n【行为准则·由推演经历塑造】{agent.system_prompt_extra}"
                         if agent.system_prompt_extra else agent.persona),
                background=agent.background,
                goals=", ".join(agent.goals) if agent.goals else "参与互动",
                # 内联兜底 prompt 无独立目录槽位：目录块在此保留追加（与旧版一致）
                round_number=round_number, recent_events=context_text + _catalog_block,
                static_knowledge=static_text, dynamic_memory=dynamic_text,
            ))]
            try:
                if self._chat_fn is not None:
                    response = await asyncio.to_thread(self._chat_fn, messages, system, 0.7)
                    content = response
                else:
                    response = await client.chat_json(messages, system=system, schema_name="action_fallback", temperature=0.6, max_tokens=1500)
                    content = extract_text(response)
                action_data = _parse_action_json(content)
            except LLMConnectionError:
                raise  # 内联兜底也连接失败 → 上抛给重试环
            except Exception as e2:
                logger.warning("[Deduction] Agent %s decision failed: %s", agent.name, e2)
                return None

        from datetime import datetime
        _declared_vis = str(action_data.get("visibility", "") or "").strip().lower()
        return SimulationAction(
            agent_id=agent.entity_id,
            action_type=action_data.get("action", "observe"),
            target_id=action_data.get("target", ""),
            content=action_data.get("content", f"{agent.name}观察着周围环境"),
            timestamp=datetime.now().isoformat(),
            # 决策 LLM 的显式 visibility 声明（语义级隐私判定），
            # 事件记录层优先采信，未声明时回退关键词判定
            metadata={"visibility": _declared_vis} if _declared_vis else {},
        )

    # ── 量化模式：决策 → 快照交互解算 → 批量应用 → 阈值淘汰 → 可选解读 ──

    # ── 前瞻规划：Rollout 反应规则 ──
    _REACTION_RULES: list[tuple[str, str, str]] = [
        ("strength", "<30", "defend"),
        ("strength", "<50", "defensive_buildup"),
        ("morale", "<20", "retreat"),
        ("supply", "<15", "invest"),
        ("cash_flow", "<15", "defensive_buildup"),
        ("morale", ">90", "attack"),
        ("support_rate", "<20", "campaign"),
    ]

    async def _rollout_candidates(
        self, agent: Any, candidates: list[dict[str, Any]],
        rule_engine: Any, current_states: dict[str, Any],
        round_number: int, lookahead: int = 3,
    ) -> list[dict[str, Any]]:
        """对每个候选动作做 2-3 轮轻量 rollout，返回附 future_score 的候选列表。

        三层误差消除：
          第一层：其他 agent 使用本轮真实 LLM 决策（_baseline_decisions）
          第二层：检测被打击方的反应（_REACTION_RULES）
        """
        import copy
        baseline = getattr(self, "_baseline_decisions", {})

        for cand in candidates:
            cloned_states = {eid: copy.deepcopy(st) for eid, st in current_states.items()}
            current_actions = dict(baseline)
            total_score = 0.0

            for r in range(lookahead):
                decisions = []
                for a in self.agents:
                    eid = a.entity_id
                    if eid not in cloned_states:
                        continue
                    if a.entity_id == agent.entity_id:
                        # 候选方：第一轮执行候选动作，后续观察
                        # P2 修复：cand 补 actor_id——resolve_round 按
                        # dec.get("actor_id") 消费决策，缺失时候选动作被整体
                        # 跳过（rollout 中候选方自身动作效果丢失，future_score
                        # 退化为纯旁观视角）
                        if r == 0:
                            decisions.append({**cand, "actor_id": eid})
                        else:
                            decisions.append({
                                "actor_id": eid, "action_type": "observe",
                                "intensity": 0.3, "target": "",
                            })
                    else:
                        act = current_actions.get(eid) or {
                            "actor_id": eid, "action_type": "observe",
                            "intensity": 0.3, "target": "",
                        }
                        decisions.append(act)

                # 应用效果
                try:
                    deltas, _interactions = rule_engine.resolve_round(
                        cloned_states, decisions, self._name_to_id, self._env,
                        collect_interactions=False)
                except Exception as _re:
                    # P2 修复：rollout 解算失败不再静默吞掉——留痕（该候选
                    # 失去前瞻基线，决策质量退化且用户不可见）
                    logger.debug("[Simulator] Rollout 解算失败 (agent=%s, R%d): %s",
                                 agent.name, round_number, _re)
                    break

                for eid, d in deltas.items():
                    if eid in cloned_states:
                        cloned_states[eid].apply_deltas(d, round_number + r,
                                                         rule_engine.ranges())

                # 第二层：检测反应
                for eid in deltas:
                    if eid == agent.entity_id or eid not in cloned_states:
                        continue
                    st = cloned_states[eid]
                    for metric, cond, new_action in self._REACTION_RULES:
                        if metric in st.metrics:
                            val = st.metrics[metric]
                            cond_ok = False
                            if cond.startswith("<"):
                                cond_ok = val < float(cond[1:])
                            elif cond.startswith(">"):
                                cond_ok = val > float(cond[1:])
                            if cond_ok:
                                current_actions[eid] = {
                                    "actor_id": eid, "action_type": new_action,
                                    "intensity": 0.6, "target": "",
                                }
                                break

                # 累积评分：考察 agent 自身的指标健康度。
                # 使用 rule_engine.health_score：剔除负向指标（如 fatigue）并作为惩罚项，
                # 旧版直接全指标求和/100 会把"疲劳高"当成优势，导致 rollout 选错候选。
                if agent.entity_id in cloned_states:
                    st = cloned_states[agent.entity_id]
                    hs = getattr(rule_engine, "health_score", None)
                    if callable(hs):
                        total_score += float(hs(st))
                    else:  # 兼容旧版规则引擎：等权平均（无负向指标修正）
                        total_score += (sum(v / 100.0 for v in st.metrics.values())
                                        / max(1, len(st.metrics)))

            cand["_future_score"] = round(total_score / max(lookahead, 1), 2)
            cand["_rollout_lookahead"] = lookahead

        return candidates

    # ── 规则注册表工具 ──
    def _ensure_rule_registry(self, agent: Any) -> None:
        """若 _rule_registry 为空但 system_prompt_extra 有旧数据，则惰性迁移。"""
        reg = getattr(agent, "_rule_registry", None)
        if reg is None:
            agent._rule_registry = []
        if not agent._rule_registry and agent.system_prompt_extra:
            for rule_text in agent.system_prompt_extra.split("；"):
                rule_text = rule_text.strip()
                if rule_text:
                    agent._rule_registry.append({
                        "text": rule_text, "source": "strategic", "charge": 0.0,
                        "round_added": 0, "effectiveness": 0, "target": "", "mode": "legacy",
                    })

    def _rebuild_shadow(self, agent: Any) -> None:
        """用 _rule_registry 重建 system_prompt_extra 影子字符串。"""
        agent.system_prompt_extra = "；".join(
            r.get("text", "") for r in agent._rule_registry if r.get("text"))

    @staticmethod
    def _char_jaccard(a: str, b: str) -> float:
        """字符 2-gram Jaccard 相似度（用于准则去重）。"""
        def _grams(s: str):
            s = (s or "").strip()
            if len(s) < 2:
                return {s}
            return {s[i:i + 2] for i in range(len(s) - 1)}
        ga, gb = _grams(a), _grams(b)
        if not ga or not gb:
            return 0.0
        return len(ga & gb) / len(ga | gb)

    def _append_rule(self, agent: Any, text: str, source: str, round_number: int,
                     charge: float = 0.0, target: str = "", mode: str = "") -> bool:
        """追加规则并同步影子。最多保留 3 条，满则替换最旧。

        去重：精确文本相同，或与现有准则 Jaccard(2-gram)>0.8 视为重复，不新增。
        """
        self._ensure_rule_registry(agent)
        text = text.strip()
        if not text:
            return False
        for r in agent._rule_registry:
            rt = (r.get("text") or "").strip()
            if rt == text:
                return False
            if self._char_jaccard(rt, text) > 0.8:
                # 高度相似 → 视为重复，保留原准则（不膨胀）
                return False
        agent._rule_registry.append({
            "text": text, "source": source, "charge": charge,
            "round_added": round_number, "effectiveness": 0,
            "target": target, "mode": mode,
        })
        if len(agent._rule_registry) > 3:
            agent._rule_registry = agent._rule_registry[-3:]
        self._rebuild_shadow(agent)
        return True

    def _count_alarmed_metrics(self, state: Any, rule_engine: Any) -> int:
        """统计处于告急线内（<=阈值×1.3）的指标数量。"""
        if state is None or rule_engine is None:
            return 0
        thr_map = getattr(rule_engine, "thresholds", lambda: {})()
        n = 0
        for m, v in getattr(state, "metrics", {}).items():
            thr = thr_map.get(m, 0)
            if thr > 0 and v <= thr * 1.3:
                n += 1
        return n

    def _replace_rule(self, agent: Any, old_text: str, new_text: str) -> bool:
        """把旧准则文本替换为新文本（source→corrected），并同步影子。"""
        self._ensure_rule_registry(agent)
        for r in agent._rule_registry:
            if r.get("text") == old_text:
                r["text"] = new_text.strip()
                r["source"] = "corrected"
                r["charge"] = 0.0
                self._rebuild_shadow(agent)
                return True
        return False

    def _remove_rule(self, agent: Any, text: str) -> bool:
        """删除指定文本的准则，并同步影子。"""
        self._ensure_rule_registry(agent)
        for i, r in enumerate(agent._rule_registry):
            if r.get("text") == text:
                del agent._rule_registry[i]
                self._rebuild_shadow(agent)
                return True
        return False

    def _decay_rules(self, round_number: int) -> None:
        """每轮调用：情绪准则按指数衰减，电荷归零后固化为理性原则。"""
        for agent in self.agents:
            self._ensure_rule_registry(agent)
            for rule in agent._rule_registry:
                if rule.get("source") != "emotional" or rule.get("charge", 0) <= 0:
                    continue
                elapsed = round_number - int(rule.get("round_added", round_number) or round_number)
                if elapsed <= 0:
                    continue
                # P2 修复：每轮 ×0.7 一次——旧版每轮重算 0.7**elapsed 并复合
                # （n 轮后累计因子 0.7^(1+2+…+n)，电荷超指数归零，情绪准则
                # 约 4 轮即固化，与"多轮指数衰减"设计不符）
                rule["charge"] = float(rule["charge"]) * 0.7
                if rule["charge"] < 0.1:
                    rule["charge"] = 0.0
                    rule["source"] = "strategic"
                    self._log("simulation",
                        f"[衰减] {agent.name} 的情绪准则已固化为理性原则: {rule.get('text', '')[:20]}")

    def _evaluate_rule_effectiveness(self, agent_id: str, rule: dict, current_round: int) -> int:
        """评估准则有效性。返回 +1 改善 / -1 恶化 / 0 无结论。"""
        added = int(rule.get("round_added", 0) or 0)
        if current_round - added < 3:
            return 0
        state = self._states.get(agent_id)
        if state is None:
            return 0
        deltas_by_metric: dict[str, float] = {}
        for h in (getattr(state, "history", []) or []):
            if int(h.get("round", 0) or 0) >= added:
                m = h.get("metric", "")
                if m:
                    deltas_by_metric[m] = deltas_by_metric.get(m, 0.0) + float(h.get("delta", 0))
        if not deltas_by_metric:
            return 0
        improved = sum(1 for d in deltas_by_metric.values() if d > 0.5)
        worsened = sum(1 for d in deltas_by_metric.values() if d < -0.5)
        if improved > worsened:
            return 1
        if worsened > improved:
            return -1
        return 0

    # ── 心智理论（ToM）──
    async def _handle_relationship_change(self, agent: Any, round_number: int, client: Any) -> None:
        """关系网络变化 → 更新对目标角色的认知判断（而非自我反思）。

        仅对决策实体（tier1 智能体）做 ToM，排除"中国军事企业清单"等非决策实体。
        """
        changed = self._pending_tom_updates.pop(agent.entity_id, [])
        decision_names = getattr(self, "_name_to_id", {})
        candidates = [t for t in changed if t in decision_names and t != agent.name]
        for target in candidates[:2]:
            await self._update_target_mental_model(agent, target, round_number, client)

    async def _update_target_mental_model(
        self, agent: Any, target_name: str, round_number: int, client: Any,
    ) -> None:
        """更新 agent 对 target_name 的认知判断。"""
        from strategy_forge.core.llm_client import Message

        from ._utils import extract_text
        recent = self._get_recent_interactions(agent.entity_id, target_name, agent.name)
        prompt = (
            f"你是 {agent.name}。你与 {target_name} 的关系刚刚发生变化。\n\n"
            f"## 你的核心人格\n{agent.persona or '（无）'}\n\n"
            f"## 近期与该目标的交互\n{recent or '（无记录）'}\n\n"
            f"## 任务\n输出一行≤30字的对该目标的认知判断"
            f"（例如：'该角色反复背叛，所有合作提议视为陷阱'）。\n只输出认知本身。"
        )
        try:
            resp = await client.chat(
                [Message(role="user", content=prompt)],
                system="你是心智分析师。",
                temperature=0.3, max_tokens=100,
                # 辅助微调用：强制关思考（同 _reflect_narrative 注）
                thinking=False,
            )
            judgment = extract_text(resp).strip()
            if judgment and "无" not in judgment:
                self._target_models.setdefault(agent.entity_id, {})[target_name] = judgment[:30]
                self._log("simulation", f"[ToM] {agent.name} 对 {target_name}: {judgment[:30]}")
        except Exception as e:
            logger.warning("[Simulator] ToM 更新失败 %s→%s: %s", agent.name, target_name, e)

    def _get_recent_interactions(self, agent_id: str, target_name: str,
                                 agent_name: str = "") -> str:
        """取 agent 与 target 最近的交互记录（供 ToM）。

        P1 修复：可见性过滤——ToM 认知判断由本函数输出构建，旧版不过滤
        私密事件：agent 的"对目标的认知"可能建立在它无权知道的私密交互上
        （私密行动者之外的旁观视角被 ToM 洗白成公开认知）。
        """
        items = []
        for e in self._event_history[-20:]:
            content = e.get("content", "")
            if not _event_visible_to(e, agent_id, agent_name):
                continue
            if e.get("agent") == agent_id and target_name in content:
                items.append(f"- [R{e.get('round','?')}] {content[:60]}")
            elif e.get("agent_name") == target_name and str(e.get("agent", "")) != agent_id:
                items.append(f"- [R{e.get('round','?')}] {target_name}: {content[:60]}")
        return "\n".join(items[-4:])

    def _tom_context(self, agent_id: str) -> str:
        """生成心智模型注入片段（对各角色的认知判断）。"""
        models = getattr(self, "_target_models", {}).get(agent_id, {})
        if not models:
            return ""
        lines = [f"- 你对{target}的认知：{judgment}" for target, judgment in models.items()]
        return "## 你对各角色的认知\n" + "\n".join(lines) + "\n"

    async def _reflect_and_adapt(self, agent: Any, round_number: int,
                                   client: Any, mode: str = "strategic") -> str | None:
        """人格动态化（量化模式）：根据 mode 分层选择模板（emotional/strategic/deep/internal）。

        仅修改 _rule_registry（并同步 system_prompt_extra 影子），不覆盖 persona。
        返回新 system_prompt_extra 字符串，或 None（无变化）。
        """
        from strategy_forge.core.llm_client import Message

        from ._utils import extract_text
        self._ensure_rule_registry(agent)
        state = self._states.get(agent.entity_id)
        if state is None:
            return None
        recent_history = (getattr(state, "history", []) or [])[-20:]
        if not recent_history:
            return None

        persona = agent.persona or "（无）"
        current_rules = agent.system_prompt_extra or "（无）"

        # 指标状态 + 告急指标
        metric_lines: list[str] = []
        critical_lines: list[str] = []
        metrics = getattr(state, "metrics", {})
        thr_map = getattr(self._rule_engine, "thresholds", lambda: {})() if self._rule_engine else {}
        for m, v in metrics.items():
            label = _mn(m, m)
            metric_lines.append(f"- {label}: {v:.0f}")
            thr = thr_map.get(m, 0)
            if thr > 0 and v <= thr * 1.3:
                critical_lines.append(f"- {label}: {v:.0f}（阈值{thr:.0f}）")
        metric_status = "\n".join(metric_lines) or "无指标数据"
        critical_metrics = "\n".join(critical_lines) or "无明显告急指标"

        # 趋势（基于 state.history 的 D2 趋势）
        trend_parts: list[str] = []
        if len(recent_history) >= 6:
            for m in {h.get("metric", "") for h in recent_history if h.get("metric")}:
                e = sum(float(h.get("delta", 0)) for h in recent_history[-10:-5] if h.get("metric") == m)
                recent = sum(float(h.get("delta", 0)) for h in recent_history[-5:] if h.get("metric") == m)
                if abs(e) < 0.5 and abs(recent) < 0.5:
                    continue
                label = _mn(m, m)
                if e < -1 and recent < -1:
                    trend_parts.append(f"{label}持续恶化")
                elif e > 1 and recent > 1:
                    trend_parts.append(f"{label}持续改善")
                elif e < -1 and recent > 0:
                    trend_parts.append(f"{label}触底反弹")
                elif e > 1 and recent < 0:
                    trend_parts.append(f"{label}由升转跌")
        trend_summary = "；".join(trend_parts) if trend_parts else "无显著趋势"

        # 路由模板
        if mode == "emotional":
            prompt = self._QPROMPT_EMOTIONAL.format(
                name=agent.name, persona=persona,
                critical_metrics=critical_metrics, recent_trends=trend_summary,
            )
            _mt, _temp, _charge, _source = 80, 0.5, 1.0, "emotional"
        elif mode == "deep":
            prompt = self._QPROMPT_DEEP.format(
                name=agent.name, persona=persona,
                critical_metrics=critical_metrics, current_rules=current_rules,
            )
            _mt, _temp, _charge, _source = 250, 0.3, 1.0, "deep"
        elif mode == "internal":
            prompt = self._QPROMPT_STRATEGIC.format(
                name=agent.name, persona=persona,
                metric_status=metric_status, trend_summary=trend_summary,
                current_rules=current_rules,
            )
            _mt, _temp, _charge, _source = 120, 0.3, 0.0, "internal"
        else:  # strategic / default
            prompt = self._QPROMPT_STRATEGIC.format(
                name=agent.name, persona=persona,
                metric_status=metric_status, trend_summary=trend_summary,
                current_rules=current_rules,
            )
            _mt, _temp, _charge, _source = 120, 0.3, 0.0, "strategic"

        try:
            resp = await client.chat(
                [Message(role="user", content=prompt)],
                # 空值纪律（同 _reflect_narrative 注）：关思考后的合规偏差
                # 使产出率 1%→98%，硬判据恢复"无需调整"为默认选项。
                # emotional/deep 模板本身要求必产出（本能应激/指标告急重构），
                # 不适用闸门，维持原 system。
                system=(
                    "你是潜意识分析师。仅当新准则会改变该角色未来多轮的"
                    "长期最优行为时才输出准则；影响仅限当下、或与现有准则"
                    "重复、或不确定时，一律只输出'无需调整'。"
                ) if mode not in ("emotional", "deep") else
                "你是潜意识分析师，输出简短行为准则或'无需调整'。",
                temperature=_temp, max_tokens=_mt,
                # 辅助微调用：强制关思考（同 _reflect_narrative 注）。
                # 叙事 _narrate_round 不在此列——用户可见散文保留全局开关质量档
                thinking=False,
            )
            text = extract_text(resp).strip()
            if not text or "无需调整" in text or "保留" in text or len(text) < 2:
                return None
            # 截断护栏：悬挂尾标点剥除；剥后不足 2 字按无调整（防半截准则入库）
            text = _sanitize_rule_text(text)
            if len(text) < 2:
                return None
            if _META_INSTRUCTION_RE.match(text):
                return None  # 元指令回吐（"禁止/不应…"），不作为准则存库
            old_extra = agent.system_prompt_extra
            added = self._append_rule(agent, text, _source, round_number,
                                      charge=_charge, mode="quantified")
            if not added:
                return None
            self._personality_log.append({
                "round": round_number, "agent": agent.name,
                "old_extra": old_extra, "new_extra": agent.system_prompt_extra,
            })
            # P2 修复：演化日志截断——旧版无上限，长推演（多轮×多 agent）
            # 无界增长且随暂停快照原样持久化
            if len(self._personality_log) > 200:
                self._personality_log = self._personality_log[-200:]
            self._log("simulation",
                       f"[人格演化] {agent.name} 新增准则[{_source}]: {text} (R{round_number})")
            return agent.system_prompt_extra
        except Exception as e:
            logger.warning("[Simulator] _reflect_and_adapt failed for %s (mode=%s): %s",
                           agent.name, mode, e)
            return None

    def _dispatch_events(self, round_number: int) -> None:
        """将本轮 _event_history 中新事件按信任度分发至各 agent 知识队列。"""
        from uuid import uuid4
        alive_ids = [a.entity_id for a in self.agents if a.entity_id in self._states]
        name_to_id = self._name_to_id
        for evt in self._event_history:
            if evt.get("round") != round_number:
                continue
            actor_id = evt.get("agent", "")
            actor_name = evt.get("agent_name", "")
            content = evt.get("content", "")
            if not actor_id or not content:
                continue
            for a_id in alive_ids:
                if a_id == actor_id:
                    continue
                is_private = (evt.get("visibility", "") or "public") == "private"
                if is_private:
                    # 可见性过滤：私密事件仅分发给参与者——否则知识传播系统
                    # 就是私密事件的泄漏通道（"延迟+失真"不等于隐私，失真后
                    # 照样泄漏事件本身）。行动者自己经 own_events 路径获取。
                    _parts = {p.strip() for p in (evt.get("participants", "") or "").split("|")
                              if p.strip()}
                    _a_name = next((a.name for a in self.agents if a.entity_id == a_id), "")
                    if a_id not in _parts and _a_name not in _parts:
                        continue
                    # P修复：参与者是事件的亲历者——直给原文，无延迟无失真。
                    # 旧版对参与者也套用信任度失真（语义错误：他不是"听说"，
                    # 而是在场）；行动者不入队（own_events 原文直给，避免重复）
                    delay = 0
                    distortion = 0.0
                else:
                    # Trust lookup: matrix is indexed by [entity_id][name]; seed_trust stores
                    # by source entity_id → target name. We need observer's entity_id (a_id)
                    # looking at actor's name.
                    trust = self.reasoner.get_trust(a_id, actor_name)
                    # Intel bonus: if observer has gathered intel on actor, reduce delay + distortion
                    intel_bonus = (self._intel_bonuses.get(a_id, {}).get(actor_name, 0.0)
                                   + self._intel_bonuses.get(a_id, {}).get(actor_id, 0.0))
                    delay = max(0, _compute_delay(trust + intel_bonus * 2.0) - int(intel_bonus))
                    distortion = _compute_distortion(trust + intel_bonus * 2.0)
                delivered_content = _distort_event_content(content, distortion)
                self._agent_knowledge.setdefault(a_id, []).append({
                    "event_id": str(uuid4()),
                    "round_occurred": round_number,
                    "deliver_round": round_number + delay,
                    "content_raw": content,
                    "content_delivered": delivered_content,
                    "actor": actor_name,
                    "target": next((k for k, v in name_to_id.items() if v == actor_id), ""),
                    "importance": 0.5,
                    "_base_distortion": distortion,  # for information decay
                })
                # 队列上限保护
                queue = self._agent_knowledge[a_id]
                if len(queue) > 500:
                    self._agent_knowledge[a_id] = queue[-500:]

    def _deliver_ripe_knowledge(self, agent_id: str, current_round: int) -> list[dict[str, Any]]:
        """交付该 agent 的已熟事件（deliver_round <= 当前轮），从队列中移除。"""
        ripe = []
        remaining = []
        for k in self._agent_knowledge.get(agent_id, []):
            # Apply information decay: events older than current_round lose precision
            age = current_round - k.get("round_occurred", current_round)
            if age > 1:
                base_dist = k.get("_base_distortion", 0.0)
                extra = 0.05 * (age - 1)
                total_dist = min(0.40, base_dist + extra)
                k["content_delivered"] = _distort_event_content(
                    k.get("content_raw", ""), total_dist)
            if k["deliver_round"] <= current_round:
                ripe.append(k)
            else:
                remaining.append(k)
        if remaining != self._agent_knowledge.get(agent_id, []):
            self._agent_knowledge[agent_id] = remaining
        return ripe

    def _build_recent_contexts(
        self, alive_agents: list, round_number: int,
    ) -> dict[str, str]:
        """组装各 agent 的「近期局势」上下文（知识队列为他人事件唯一来源）。

        P修复（传播旁路修复）：旧版 own_events 把「所有可见的他人事件」原文
        混入上下文并排在队列条目之后——原文路径直给对手最新行动，知识队列
        的信任度延迟/失真/衰减/谍报加成全部失效（实证：8 条上下文中 5 条为
        原文直给，队列压制的对手事件同样原文可见）。现：
          - 自己的行动：原文直给（自我认知无需传播）；
          - 他人的事件：仅经知识队列（延迟/失真/衰减/谍报加成真实生效），
            并署名行动者（旧版队列条目无署名，通道统一后需可辨认行为主体）；
          - 私密事件：参与者经 _dispatch_events 直给原文（亲历无失真）。
        """
        contexts: dict[str, str] = {}
        for a in alive_agents:
            ripe = self._deliver_ripe_knowledge(a.entity_id, round_number)
            items: list[str] = []
            for k in ripe[-8:]:
                items.append(f"• [{k['round_occurred']}] {k.get('actor', '?')}: "
                             f"{k['content_delivered']}")
            own_events = [e for e in self._event_history[-5:]
                          if e.get("agent") == a.entity_id]
            for e in own_events:
                text = e.get("content", "")[:80]
                items.append(f"• [R{e.get('round', '?')}]（自己）{text}")
            contexts[a.entity_id] = "\n".join(items[-8:]) or "（无近期事件）"
        return contexts

    def _grant_intel_bonuses(self, decisions: list[dict[str, Any]],
                             states: dict[str, Any],
                             inter_by_actor: dict[str, list[dict[str, Any]]]) -> None:
        """谍报信息优势授予（从轮结算内联逻辑提取，行为不变，便于回归测试）。

        决策 target（名称/多目标分隔符）归一化为 entity_id 后与 interactions
        的 target（entity_id 口径）比较；命中含 _intel_exposed 标记的交互则
        为 (actor, target名称) 累积 +2.0 信息优势（上限 5.0，供事件传递
        延迟/失真折扣消费，见 _dispatch_events）。
        """
        for dec in decisions:
            actor = dec.get("actor_id", "")
            tgts = dec.get("target", "")
            tgts_list = [t.strip() for t in re.split(r'[,，、;；]', str(tgts or "")) if t.strip()]
            for tgt in tgts_list:
                tgt_id = self._name_to_id.get(tgt)
                if not tgt_id or tgt_id not in states:
                    continue
                inter = next((it for it in inter_by_actor.get(actor, [])
                              if it.get("target") == tgt_id), None)
                if not inter:
                    continue
                if any("_intel_exposed" in str(k) for k in inter.get("deltas", {})):
                    bonus = self._intel_bonuses.setdefault(actor, {}).get(tgt, 0.0)
                    self._intel_bonuses.setdefault(actor, {})[tgt] = min(5.0, bonus + 2.0)
                    self._log("simulation", f"[谍报] {actor} 对 {tgt} 获得信息优势 (+2.0, 总和={bonus+2.0:.1f})")

    def _update_reputation_after_round(self, decisions: list[dict[str, Any]],
                                        name_to_id: dict[str, str]) -> None:
        """根据本轮交互自动更新 agent 间的信任度。"""
        id_to_name = {v: k for k, v in name_to_id.items()}
        for dec in decisions:
            actor = dec.get("actor_id", "")
            action = dec.get("action_type", "")
            intensity = float(dec.get("intensity", 0.5))
            if not actor:
                continue
            # 修复（第二轮审计）：多目标拆分——LLM 常输出 "A、B" 形式；旧版把
            # 整串当单一 target → id→name 与名称查找都落空 → 信任更新静默
            # 跳过。拆分口径与 _grant_intel_bonuses 的 re.split 多分隔符对齐。
            raw_target = str(dec.get("target", "") or "")
            targets = [t.strip() for t in re.split(r'[,，、;；]', raw_target) if t.strip()]
            if not targets:
                continue
            delta = 0.0
            if action in self.reasoner._TRUST_HOSTILE_ACTIONS:
                delta = -2.5 * intensity
            elif action in self.reasoner._TRUST_FRIENDLY_ACTIONS:
                delta = +1.5 * intensity
            if abs(delta) <= 0.01:
                continue
            for target_id in targets:
                # target 可能是实体 id 或名称（LLM 常直接输出名称）；旧版只做
                # id→name 反向查找，target 为名称时永远查不到 → 信任矩阵不更新
                if target_id in name_to_id:
                    target_name = target_id
                else:
                    target_name = id_to_name.get(target_id, "")
                if not target_name:
                    continue
                self.reasoner.adjust_trust(actor, target_name, delta)
                # 对称更新：信任矩阵约定为 [源 entity_id][目标 name]（见 seed_trust
                # 与 _dispatch_events 的 get_trust(a_id, name) 查找）。旧版传
                # (target_name, actor)，两个键全部颠倒 → 写入永远读不到。
                target_eid = name_to_id.get(target_name, "")
                actor_name = id_to_name.get(actor, "")
                if target_eid and actor_name:
                    self.reasoner.adjust_trust(target_eid, actor_name, delta * 0.6)

    def _schedule_delay_effects(self, re_engine: Any, states: dict[str, Any],
                                decisions: list[dict], round_number: int) -> None:
        """轮后调度延迟效应（自定义规则包 delay_effects）。

        修复（P3）：① 淘汰锁定——死实体（is_alive==False）不再调度延迟，
        与结算侧 resolve_delays 的 is_alive 守卫对齐（旧版死实体仍累积
        _pending_delays，永不结算且随快照膨胀）。② 自定义规则包的
        delay/effects 值可能非数值（str/null）——int()/乘法会抛 TypeError
        中断整轮结算，现逐项防御跳过。提取为方法供单元测试。
        """
        for dec in decisions:
            actor = dec.get("actor_id")
            if actor not in states:
                continue
            if not re_engine.is_alive(states[actor]):
                continue
            for action, sub_intensity, _target in re_engine._iter_subactions(dec):
                delay_cfg = re_engine.pack.get("delay_effects", {}).get(action)
                if not delay_cfg or sub_intensity <= 0:
                    continue
                try:
                    dr = int(delay_cfg.get("delay", 1))
                except (TypeError, ValueError):
                    dr = 1
                eff: dict[str, float] = {}
                for k, v in (delay_cfg.get("effects", {}) or {}).items():
                    try:
                        eff[k] = float(v) * sub_intensity
                    except (TypeError, ValueError):
                        continue
                if eff:
                    states[actor].schedule_delays(
                        round_number, dr, eff,
                        src={"agent_id": actor, "action": action, "round": round_number})

    def _write_delay_causal(self, target_id: str, fired: list) -> None:
        """延迟效应到期归因：回溯源事件写 CAUSED 边。

        延迟后果此前只进状态结算、不进因果图（终局状态变化量大于因果图
        可解释量）。源事件按 (agent_id, round) 唯一定位——每 agent 每轮仅
        一个事件节点；缺失时（resume 裁剪等）跳过并记 debug，不阻断结算。
        """
        if not self._persist_events or self.graph is None or not fired:
            return
        try:
            for item in fired:
                src = item.get("src") or {}
                aid = src.get("agent_id", "")
                rnd = src.get("round")
                if not aid or rnd is None:
                    continue
                eid = self.graph.find_event_by_agent_round(aid, int(rnd))
                if not eid:
                    logger.debug("[Simulator] 延迟因果归因跳过：源事件缺失 agent=%s round=%s", aid, rnd)
                    continue
                for metric, amount in (item.get("effects") or {}).items():
                    self.graph.add_caused(eid, target_id, metric, float(amount))
        except Exception as e:
            logger.warning("[Simulator] 延迟效应因果边写入失败: %s", e)

    def _flush_final_delays(self, re_engine: Any, states: dict[str, Any],
                            round_number: int, ranges: dict[str, Any],
                            force: bool = False) -> None:
        """末轮冲刷：apply_round 超过 total_rounds 的延迟旧版永不结算、静默丢失。

        末轮把所有剩余待决延迟立即结算（仍受淘汰锁定：死实体的待决延迟
        直接丢弃不应用，防止出局实体指标复活）。提取为方法供单元测试。

        修复（第二轮审计）：新增 force 参数——编排器提前终止（目标收敛
        break / 全灭 break）时实际末轮 < total_rounds，旧版守卫恒假 →
        待决延迟永不结算、静默丢失，终局裁决与叙事可能矛盾。force=True
        时无视 total_rounds 守卫立即冲刷。
        """
        if not force and (self.total_rounds <= 0 or round_number < self.total_rounds):
            return
        for _eid, st in states.items():
            if not re_engine.is_alive(st):
                st.flush_delays()  # 丢弃，不应用
                continue
            flush_d = st.flush_delays()
            if flush_d:
                st.apply_deltas(flush_d, round_number, ranges)
                # 冲刷项同样归因入因果图（与结算口径一致；getattr 守卫同 resolve 侧）
                _w = getattr(self, "_write_delay_causal", None)
                if _w:
                    _w(_eid, getattr(st, "_last_fired", []))

    def flush_pending_delays_final(self, round_number: int) -> None:
        """强制结算全部待决延迟（编排器提前终止时调用：收敛/全灭 break）。

        仅量化模式有效（叙事模式无延迟效应机制）。调用方应传入实际末轮
        轮号（结算历史记账用）。
        """
        if not self._quantified or self._rule_engine is None or not self._states:
            return
        ranges = self._rule_engine.ranges()
        self._flush_final_delays(self._rule_engine, self._states,
                                 round_number, ranges, force=True)

    async def _run_round_quantified(self, round_number: int) -> SimulationRound:
        from datetime import datetime

        from strategy_forge.core.config import config as _cfg
        from strategy_forge.core.llm_client import DeductionLLMClient as LLMClient

        sim_round = SimulationRound(round_number=round_number)
        re_engine = self._rule_engine
        states = self._states
        client = LLMClient()

        alive_agents = [a for a in self.agents
                        if a.entity_id in states and re_engine.is_alive(states[a.entity_id])]
        if not alive_agents:
            return sim_round

        ordered = list(alive_agents)
        self._rng.shuffle(ordered)

        # Pre-build O(1) entity-id→index map for spatial lookups
        # P1 修复：索引口径必须与空间数组一致——sp.positions 由 build_context
        # 按全量 entity_ids（含死实体，states 不剪枝）构建且经 prev_spatial
        # 跨轮沿用；旧版按存活列表建索引，首个实体死亡后所有存活实体的空间
        # 下标系统性错位 → 决策 prompt 渲染到别的实体的坐标/距离/碰撞状态。
        _full_ids = [a.entity_id for a in self.agents if a.entity_id in states]
        alive_id_to_idx = {eid: i for i, eid in enumerate(_full_ids)} if _full_ids else {}

        def others_ctx(self_id: str) -> str:
            # B1: 只渲染 Top-K 最相关他方(盟友/对手>最近>最危急)，其余仅计数量，
            # 把每 agent prompt 的他方块从 O(N) 降到 O(K)，消除 O(N^2) 与逐轮膨胀。
            # 认知化渲染：他方块只含"公开可观察信息 + 你的认知"——
            # 公开指标（规则包声明）、空间距离、ToM 判断；
            # 不渲染他方真实指标/趋势/聚合值（全知视角绕过信息差），
            # 也不渲染其近期行动（原文直给=旁路知识队列，行动信息经
            # 近期局势通道以信任度延迟/失真送达）
            from strategy_forge.core.config import config as _c
            topk = max(1, int(getattr(_c, "deduction_sim_others_topk", 10)))
            public_metrics = re_engine.public_metrics()
            idx_self = alive_id_to_idx.get(self_id)
            sp = self._spatial_state
            rel = getattr(self, "_rel_context", {}).get(self_id, {}) or {}
            important = set(rel.get("allies", []) or []) | set(rel.get("opponents", []) or [])

            def _dist(a) -> float | None:
                if sp is not None and idx_self is not None:
                    io = alive_id_to_idx.get(a.entity_id)
                    if io is not None and idx_self < len(sp.positions) and io < len(sp.positions):
                        return float(np.linalg.norm(sp.positions[idx_self] - sp.positions[io]))
                return None

            others = [a for a in alive_agents if a.entity_id != self_id]
            if not others:
                return "（无其他参与方）"

            def _salience(a):
                st = states[a.entity_id]
                rel_pri = 0 if st.name in important else 1
                d = _dist(a)
                mtot = sum(st.metrics.values()) if st.metrics else 0.0
                return (rel_pri, d if d is not None else 1e9, mtot)

            ranked = sorted(others, key=_salience)
            shown, rest = ranked[:topk], ranked[topk:]

            def _detail(a) -> str:
                st = states[a.entity_id]
                # 认知化渲染（纯函数 _render_other_entity_line 可单测）：
                # 公开指标/空间距离/ToM——不含他方真实指标与趋势；行动信息
                # 不在此渲染（原文直给=旁路知识队列），一律走近期局势通道
                return _render_other_entity_line(
                    st.name, getattr(st, "domain", ""), st.metrics or {},
                    public_metrics,
                    _dist(a),
                    # P1 修复：视角错误——_target_models 按 [观察者id][目标名]
                    # 索引（_update_target_mental_model 写入），旧版取 a 的
                    # （对 st，即 a 自己的）心智模型 → 恒空（agent 从不建模
                    # 自己），ToM 认知从未渲染进 others_ctx。应取 self_id
                    # 对 a 的认知。
                    (self._target_models.get(self_id, {}) or {}).get(st.name, ""),
                )

            lines = [_detail(a) for a in shown]
            if rest:
                # 不渲染全局指标聚合——聚合值同样泄露他方状态（全知视角）
                lines.append(f"其余 {len(rest)} 方（未深入观察，状态未知）")
            return "\n".join(lines) or "（无其他参与方）"

        def env_context() -> str:
            """Build terrain/weather description for the LLM prompt."""
            parts = []
            if self._env:
                weather = self._env.get("weather", "").strip()
                terrain = self._env.get("terrain", "").strip()
                if weather:
                    parts.append(f"天气: {weather}")
                if terrain:
                    parts.append(f"地形: {terrain}")
            if parts:
                return "； ".join(parts)
            return ""

        def spatial_self_ctx(self_id: str) -> str:
            if self._spatial_state is None:
                return ""
            sp = self._spatial_state
            idx = alive_id_to_idx.get(self_id)
            if idx is None or idx >= len(sp.positions):
                return ""
            pos = sp.positions[idx]
            dists: list[tuple[str, float]] = []
            for i, a in enumerate(alive_agents):
                if a.entity_id == self_id or i >= len(sp.positions):
                    continue
                d = float(np.linalg.norm(sp.positions[idx] - sp.positions[i]))
                if d < 200:
                    dists.append((a.name, d))
            dists.sort(key=lambda x: x[1])
            lines = [f"位置: ({pos[0]:.0f}, {pos[1]:.0f}, {pos[2]:.0f})"]
            if dists:
                lines.append("邻近实体: " + "; ".join(f"{n}({d:.0f}m)" for n, d in dists[:5]))
            # Collision contact
            in_contact = []
            for i, a in enumerate(alive_agents):
                if a.entity_id == self_id or i >= len(sp.positions):
                    continue
                d = float(np.linalg.norm(sp.positions[idx] - sp.positions[i]))
                min_d = sp.radii[idx] + sp.radii[i] if i < len(sp.radii) else 10
                if d < min_d:
                    in_contact.append(a.name)
            if in_contact:
                lines.append("接触/碰撞中: " + "、".join(in_contact))
            return "\n".join(lines)

        # Clear round-level caches at start of round
        if self._preprocessor is not None and hasattr(self._preprocessor, "clear_round_cache"):
            self._preprocessor.clear_round_cache()

        async def _recall(agent: DeductionAgentProfile) -> tuple[str, str]:
            _rk = max(1, _cfg.deduction_sim_recall_topk)
            _rc = max(200, _cfg.deduction_sim_recall_chars)
            return await self._shared_dual_recall(agent, _rk, _rc)

        # Pre-compute per-agent contexts once before concurrent execution
        _other_ctxs = {a.entity_id: others_ctx(a.entity_id) for a in alive_agents}
        _spatial_ctxs = {a.entity_id: spatial_self_ctx(a.entity_id) for a in alive_agents}
        _env_ctx = env_context()
        # ── 增强因果反馈：per-agent 上次行动复盘 ──
        _causal_ctxs = {
            a.entity_id: getattr(self, "_last_round_outcomes", {}).get(a.entity_id, "")
            for a in alive_agents
        }
        # ── 信息传播：per-agent 近期事件（信任度驱动延迟/失真）──
        # P修复：组装提取为 _build_recent_contexts——own_events 原文旁路
        # 知识队列的修复 + 队列条目署名行动者（详见方法 docstring）
        _recent_ctxs = self._build_recent_contexts(alive_agents, round_number)

        async def decide(agent: DeductionAgentProfile) -> dict[str, Any] | None:
            from strategy_forge.core.config import config as _cr
            from strategy_forge.core.llm_client import LLMConnectionError
            fails = 0
            max_passes = max(0, _cr.deduction_llm_retry_passes)
            while True:
                try:
                    if self._cancel is not None and self._cancel.is_set():
                        return None
                    static_text, dynamic_text = await _recall(agent)
                    _tom = self._tom_context(agent.entity_id)
                    if _tom:
                        dynamic_text = _tom + "\n" + (dynamic_text or "")
                    rel_ctx = self._rel_context.get(agent.entity_id, {}).get("summary", "")
                    causal = _causal_ctxs.get(agent.entity_id, "")
                    agent_recent = _recent_ctxs.get(agent.entity_id, "（无近期事件）")
                    d = await self.reasoner.reason_quantified(
                        agent, states[agent.entity_id], re_engine,
                        recent_events=agent_recent, other_context=_other_ctxs.get(agent.entity_id, ""),
                        round_number=round_number, client=client,
                        static_knowledge=static_text, dynamic_memory=dynamic_text,
                        relationship_context=rel_ctx, causal_feedback=causal,
                        spatial_context=_spatial_ctxs.get(agent.entity_id, ""),
                        env_context=_env_ctx,
                        multi_candidate=getattr(self, "_enable_rollout", False),
                    )
                    d["actor_id"] = agent.entity_id

                    # ── 前瞻规划：如果设定了 enable_rollout，做多候选评分 ──
                    if getattr(self, "_enable_rollout", False):
                        try:
                            candidates_raw = d.get("_candidates", [])
                            if candidates_raw and len(candidates_raw) > 1:
                                scored = await self._rollout_candidates(
                                    agent, candidates_raw, re_engine,
                                    states, round_number, lookahead=3)
                                if scored:
                                    best = max(scored, key=lambda c: c.get("_future_score", 0))
                                    best["actor_id"] = agent.entity_id
                                    best["_original"] = d
                                    best["_rollout_score"] = best.get("_future_score", 0)
                                    best["driver"] = "llm_rollout"
                                    return best
                        except Exception:
                            pass  # rollout 失败 → 安全回退到 LLM 直接决策

                    return d
                except LLMConnectionError as e:
                    fails += 1
                    if fails > max_passes:
                        raise
                    delay = min(60.0, 5.0 * (2 ** (fails - 1)))
                    self._log("simulation", f"{agent.name} LLM 连接失败({fails}/{max_passes+1})，{delay:.0f}s 后重试… | {e.endpoint}: {e.cause}")
                    await asyncio.sleep(delay)

        if self._cancel is not None and self._cancel.is_set():
            # 修复（第二轮审计）：取消轮不提交——旧版此处返回空轮，编排器
            # 仍会把它追加进 rounds 列表并递增 current_round → 暂停快照里
            # 出现 0 动作的幽灵轮，报告时间线多出一个空轮。现立即 raise，
            # 该轮不提交，快照保持轮前状态。
            raise _PhaseCancelledError()
        # ── FSM 分流：上一轮的 FSM 状态决定本轮哪些代理走 LLM ──
        fsm_state_map = getattr(self, "_last_fsm_states_map", None) or {}
        fsm_action_map = getattr(self, "_last_fsm_actions_map", None) or {}
        fsm_command = getattr(self, "_last_fsm_command_states", {"combat"})

        # 第一遍（顺序）：override / FSM 走确定性动作（纯 Python、含状态消费），
        # command 态标记为 None 待第二遍并发 LLM 决策；plan 与 ordered 索引对齐以保序。
        plan: list[dict[str, Any] | None] = []
        for _i, agent in enumerate(ordered):
            # ── 用户强制 override：最高优先，跳过 FSM 与 LLM ──
            ov = self._pop_override(agent)
            if ov is not None:
                ov["actor_id"] = agent.entity_id
                ov["driver"] = "forced"
                plan.append(ov)
                self._log("simulation", f"[用户强制] {agent.name} → {ov.get('action_type')}")
                continue
            # Check if FSM should drive this agent (entity_id based lookup, not index)
            state = fsm_state_map.get(agent.entity_id) if fsm_state_map else None
            act = fsm_action_map.get(agent.entity_id) if fsm_action_map else None
            if state is not None and state not in fsm_command and act is not None:
                # FSM deterministic action — skip LLM（仅当确有确定性动作；None 表示交还 LLM）
                act = dict(act)
                # 数据差异化描述：结合当前指标最危险项，避免"[FSM] observe"千篇一律
                act["rationale"] = self._describe_fsm_action(agent, state, act.get("action_type", "observe"))
                act["driver"] = "fsm"
                act["actor_id"] = agent.entity_id
                plan.append(act)
                continue
            plan.append(None)  # command 态 / observe 交还 / 无状态 → 待并发 LLM 决策

        # 第二遍：command 态 agent 并发 LLM 决策（上限 = FORGE_MAX_CONCURRENT），按索引回填保序
        llm_idx = [i for i, p in enumerate(plan) if p is None]
        # P1 修复：gather 前快照 reasoner 可变态——reason_quantified 经
        # _record_action_type 写 _recent_action_types（跨轮去重依据）。
        # 下方连接故障/取消 raise 时本轮决策整体丢弃，不回滚则被丢弃轮
        # 的"幽灵动作"污染后续轮次的去重打分。
        from collections import defaultdict as _dd_q
        _snap_rat = {k: list(v) for k, v in self.reasoner._recent_action_types.items()}

        def _rollback_q_state() -> None:
            self.reasoner._recent_action_types = _dd_q(
                list, {k: list(v) for k, v in _snap_rat.items()})

        def _return_overrides() -> None:
            """归还 plan 装配期间已弹出的用户强制 override（_pop_override
            已消费 remaining）。本轮整体丢弃（连接故障/取消）前必须调用，
            否则用户显式干预被失败轮静默吞掉。
            store 条目仍存在（remaining 未耗尽，弹出时已原地减过）则 +1 恢复；
            已弹出（remaining 耗尽）则按决策 dict 携带的原字段重建，
            remaining 恢复为弹出前值（_ov_remaining + 1）。"""
            store = self._fsm_override_store
            if store is None:
                return
            for p in plan:
                if isinstance(p, dict) and p.get("driver") == "forced":
                    _key = p.pop("_ov_store_key", None) or p.get("actor_id")
                    if not _key:
                        continue
                    if _key in store:
                        try:
                            store[_key]["remaining"] = int(store[_key].get("remaining", 0)) + 1
                        except (TypeError, ValueError):
                            store[_key]["remaining"] = 1
                    else:
                        try:
                            _rem = max(1, int(p.get("_ov_remaining", 0)) + 1)
                        except (TypeError, ValueError):
                            _rem = 1
                        _restored = {k: v for k, v in p.items()
                                     if not k.startswith("_ov_") and k != "driver"}
                        _restored["remaining"] = _rem
                        store[_key] = _restored

        if llm_idx and not (self._cancel is not None and self._cancel.is_set()):
            from strategy_forge.core.llm_client import LLMConnectionError
            llm_results = await asyncio.gather(
                *(decide(ordered[i]) for i in llm_idx), return_exceptions=True)
            conn_fails = sum(1 for r in llm_results if isinstance(r, LLMConnectionError))
            if conn_fails > 0:
                ratio = conn_fails / max(1, len(llm_idx))
                if ratio >= (_cfg.deduction_sim_fail_ratio if '_cfg' in dir() else 0.75):
                    first = next((r for r in llm_results if isinstance(r, LLMConnectionError)), None)
                    _rollback_q_state()
                    # P2 修复：连接故障 raise 与取消同属"本轮不提交"语义——
                    # 旧版只归还取消路径的 override，此路径漏归还（用户干预
                    # 在基础设施故障下被消耗且无日志痕迹）
                    _return_overrides()
                    raise ConnectionFailureError(str(first) if first else f"连接故障：{conn_fails}/{len(llm_idx)} agent 无法连接 LLM")
            for i, raw in zip(llm_idx, llm_results, strict=False):
                if isinstance(raw, BaseException):
                    self._log("simulation", f"agent {ordered[i].name} 决策失败: {raw}")
                else:
                    plan[i] = raw
                    # P0 修复：量化路径解析失败留痕（与叙事路径机制对齐）——
                    # reason_quantified 回退 observe 时携带 llm_fail 标记，
                    # 旧版直接进 plan 零痕迹，全场静默 observe 无法察觉
                    _qf = raw.get("llm_fail") if isinstance(raw, dict) else None
                    if _qf:
                        self._log("simulation",
                                  f"{ordered[i].name} 决策调用异常（已回退 observe）: {_qf}")

        # 按 ordered 原序装配 decisions（跳过 override/FSM 之外未成功的项）
        decisions: list[dict[str, Any]] = [p for p in plan if p is not None]
        # 修复（第二轮审计）：取消轮不提交——取消发生在决策阶段之后、结算
        # 之前时，旧版会以"部分/空决策"完成结算并提交该轮（半结算状态
        # 扭曲后续轮次与终局裁决）。现立即 raise，状态不动。
        if self._cancel is not None and self._cancel.is_set():
            # P1 修复：回滚 reasoner 可变态（gather 可能已执行；未执行时为
            # 无操作——快照与当前态一致）
            _rollback_q_state()
            # 归还 plan 装配期间已弹出的用户强制 override（_pop_override
            # 已消费 remaining），否则本轮用户干预被静默吞掉。
            _return_overrides()
            raise _PhaseCancelledError()

        # ── 前瞻规划：保存本轮真实 LLM 决策为下轮的 Rollout 基线 ──
        if self._enable_rollout:
            self._baseline_decisions = {}
            for dec in decisions:
                self._baseline_decisions[dec.get("actor_id", "")] = {
                    "actor_id": dec.get("actor_id", ""),
                    "action_type": dec.get("action_type", "observe"),
                    "target": dec.get("target", ""),
                    "intensity": dec.get("intensity", 0.5),
                }

        # ── 轮前：自动效应（条件触发，逐实体结算）+ 延迟效应到期结算 ──
        # 淘汰锁定：已死实体(is_alive==False)跳过结算，防止自动效应/延迟效应
        # 让出局实体指标复活（旧版对全部 states 无差别结算 → 死人回血）。
        ranges = re_engine.ranges()
        auto_deltas = re_engine.evaluate_auto_effects(states)
        for eid, d in auto_deltas.items():
            if eid in states and re_engine.is_alive(states[eid]):
                states[eid].apply_deltas(d, round_number, ranges)
        for _st_id, st in states.items():
            delay_d = st.resolve_delays(round_number)
            if delay_d and re_engine.is_alive(st):
                st.apply_deltas(delay_d, round_number, ranges)
                # 因果图覆盖延迟后果：到期项带归因源者写 CAUSED 边
                # （getattr 守卫：单元测试以 SimpleNamespace 桩调用本方法）
                _w = getattr(self, "_write_delay_causal", None)
                if _w:
                    _w(_st_id, getattr(st, "_last_fired", []))

        # 轮初快照(批量应用语义) + 交互解算（收集逐交互归因，供因果链硬档写入）
        deltas, interactions = re_engine.resolve_round(
            states, decisions, self._name_to_id, self._env, collect_interactions=True)
        # 淘汰锁定（保守版）：死实体不参与本轮结算——自身效应与作为目标受击
        # 的增量一并丢弃，避免 resolve_round 把 delta 写给已出局实体。
        for _eid in list(deltas.keys()):
            if _eid in states and not re_engine.is_alive(states[_eid]):
                del deltas[_eid]
        inter_by_actor: dict[str, list[dict[str, Any]]] = {}
        for _it in interactions:
            bucket = inter_by_actor.get(_it["actor"])
            if bucket is None:
                inter_by_actor[_it["actor"]] = [_it]
            else:
                bucket.append(_it)
        # Bulk JIT delta application for large entity counts
        if len(states) >= 20:
            _bulk_apply_deltas(states, deltas, ranges, re_engine.metrics(),
                               round_number=round_number, is_alive_fn=re_engine.is_alive)
        else:
            for eid, d in deltas.items():
                if eid in states and re_engine.is_alive(states[eid]):
                    states[eid].apply_deltas(d, round_number, ranges)

        # ── 轮后：调度延迟效应 + 增强因果反馈 ──
        self._last_round_outcomes: dict[str, str] = {}
        for dec in decisions:
            actor = dec.get("actor_id")
            if actor not in states:
                continue
            my_deltas = deltas.get(actor, {})
            # target 归一化：LLM 输出的 target 可能是名称/多目标("A,B")，
            # 而 deltas 以实体 id 为键——旧版直接 deltas.get(target) 永远落空，
            # "对目标的影响"段落形同虚设。现逐目标解析并聚合增量。
            _raw_tgts = [t.strip() for t in re.split(r'[,，、;；]', str(dec.get("target", "") or ""))
                         if t.strip()]
            target_deltas: dict[str, float] = {}
            _resolved_tids: list[str] = []
            for _rt in _raw_tgts:
                _tid = self._name_to_id.get(_rt) or (_rt if _rt in states else "")
                if _tid and _tid in states and _tid != actor:
                    _resolved_tids.append(_tid)
                    for _k, _v in deltas.get(_tid, {}).items():
                        target_deltas[_k] = target_deltas.get(_k, 0.0) + _v
            action = dec.get("action_type", "?")
            agent = next((a for a in self.agents if a.entity_id == actor), None)
            nm = agent.name if agent else actor[:8]
            # 目标显示名：优先 agent 名称，退回原始字符串（旧版直接显示 id/名称混排）
            target_name = "自身"
            if _resolved_tids:
                _tagent = next((a for a in self.agents if a.entity_id == _resolved_tids[0]), None)
                target_name = _tagent.name if _tagent else _raw_tgts[0]
            target_id = _resolved_tids[0] if _resolved_tids else ""
            auto_d = auto_deltas.get(actor, {})
            # 增强因果反馈（多段落叙事）
            feedback = _build_causal_feedback(
                actor_id=actor, actor_name=nm, action=action,
                target_id=target_id or "", target_name=target_name,
                my_deltas=my_deltas, target_deltas=target_deltas,
                auto_deltas=auto_d, event_history=self._event_history,
                round_number=round_number, name_to_id=self._name_to_id,
            )
            self._last_round_outcomes[actor] = feedback

        # ── 延迟效应调度（提取为方法，P3 修复：淘汰锁定 + 非数值防御）──
        self._schedule_delay_effects(re_engine, states, decisions, round_number)

        # ── 末轮冲刷（P3）：apply_round 超过 total_rounds 的延迟旧版永不结算 ──
        self._flush_final_delays(re_engine, states, round_number, ranges)

        # ── 声誉系统：根据本轮交互自动更新信任度 ──
        self._update_reputation_after_round(decisions, self._name_to_id)

        # ── 谍报处理：检测 _intel_exposed 标记 → 授予信息优势 ──
        # 旧版三重失效：① interactions 的 target 是实体 id，而决策 target 是名称，
        # 直接比较永不相配；② 首个 if 块是 pass 死代码且 deltas 值为 float 永不满足
        # isinstance(d, dict)；③ 仅按 ASCII 逗号切分多目标。现统一归一化为 id 比较。
        self._grant_intel_bonuses(decisions, states, inter_by_actor)

        # ── Algorithm module chain (ODE + Physics) ──
        if self._algorithm_modules and self._rule_engine is not None:
            from strategy_forge.algorithms.module_utils import (
                apply_context_results,
                build_context,
                rekey_fsm_blob,
            )
            entity_ids = [a.entity_id for a in self.agents if a.entity_id in states]
            ctx = build_context(states, self._rule_engine, entity_ids, round_number,
                                prev_spatial=getattr(self, "_spatial_state", None),
                                prev_fsm_state=getattr(self, "_last_fsm_state_blob", None),
                                spatial_seed=self._spatial_seed)
            for mod in self._algorithm_modules:
                try:
                    ctx = mod.execute(ctx)
                except Exception as e:
                    self._log("simulation", f"模块 {mod.name} 执行异常: {e}")
            apply_context_results(ctx, states, entity_ids, self._rule_engine)
            # Cache spatial state for next round's decision prompts
            if hasattr(ctx, "spatial"):
                self._spatial_state = ctx.spatial
            # Cache FSM 跨轮状态（streak/observe 计数），供下一轮 build_context 回注
            fsm_blob = ctx.metadata.get("fsm.state_blob")
            if fsm_blob is not None:
                self._last_fsm_state_blob = rekey_fsm_blob(fsm_blob, entity_ids)
            # Save FSM state for next round's agent decision split
            if "fsm.agent_states" in ctx.metadata:
                raw_states = list(ctx.metadata["fsm.agent_states"])
                raw_actions = list(ctx.metadata.get("fsm.agent_actions", []))
                # 按 entity_id 建映射表，避免下一轮 agent 淘汰后索引错位
                self._last_fsm_states_map = {
                    entity_ids[i]: raw_states[i] for i in range(len(raw_states))
                } if len(raw_states) == len(entity_ids) else {}
                self._last_fsm_actions_map = {}
                if raw_actions and len(raw_actions) == len(entity_ids):
                    for i in range(len(raw_actions)):
                        if raw_actions[i] is not None:
                            self._last_fsm_actions_map[entity_ids[i]] = dict(raw_actions[i])
                self._last_fsm_command_states = set(
                    ctx.metadata.get("fsm.command_states", ["combat"])
                )

        # 构造行动 + 内存事件历史
        # 阶段 2 过程耦合：每个行动的叙事（content，结果未知时写下）与本轮
        # 规则引擎真实结算（deltas）在构建时刻即做一致性核对，结果写入
        # metadata["outcome"]——报告逐事件标注、质量评估逐行动打分都消费它。
        from strategy_forge.core.deduction_eval import mark_action_outcome
        for dec in decisions:
            actor = dec["actor_id"]
            agent = next((a for a in self.agents if a.entity_id == actor), None)
            nm = agent.name if agent else actor[:8]
            d_applied = deltas.get(actor, {})
            delta_txt = ", ".join(f"{k}{v:+.1f}" for k, v in d_applied.items())
            alloc = dec.get("actions") or None
            alloc_txt = ""
            if alloc:
                alloc_txt = ", ".join(
                    f"{a.get('action_type', '')}{float(a.get('weight', 0)):.2f}"
                    + (f"→{a.get('target')}" if a.get("target") else "")
                    for a in alloc
                )
                content = dec.get("rationale", "") or f"{nm} 资源分配: {alloc_txt}"
            else:
                content = dec.get("rationale", "") or f"{nm} 执行 {dec['action_type']}"
            meta: dict[str, Any] = {
                "intensity": dec.get("intensity", dec.get("budget", 0.5)),
                "deltas": d_applied,
                "metrics": dict(states[actor].metrics) if actor in states else {},
                "outcome": mark_action_outcome(content, d_applied),
            }
            if alloc:
                meta["budget"] = dec.get("budget", dec.get("intensity", 0.5))
                meta["allocation"] = alloc
            # 可见性解析（显式声明优先，关键词兜底）+ 参与者名单。
            # 旧版量化模式事件不带 visibility/participants——私密行动在
            # 量化模式完全无隐私（知识传播/向量召回一律当公开事件处理）
            from .narrative_actions import resolve_visibility as _rv_q
            _q_vis = _rv_q(dec["action_type"], content, dec.get("visibility"))
            _q_target = str(dec.get("target", "") or "").strip()
            # P2 修复：多目标串（"A, B"）先拆分再逐目标解析 id——旧版整串作为
            # 单一 token 进 participants，而 _event_visible_to/知识分发/向量召回
            # 均按 "|" 精确拆分比对，指向自己的私密多目标行动对所有目标不可见
            # （隐私语义被破坏为"无人知晓"）。拆分先例同 _grant_intel_bonuses/
            # resolve_round 的 "A,B" 处理。
            _q_tokens: list[str] = []
            for _t in re.split(r"[,，、;；]", _q_target):
                _t = _t.strip()
                if not _t:
                    continue
                _tok = getattr(self, "_name_to_id", {}).get(_t, "") or _t
                if _tok not in _q_tokens:
                    _q_tokens.append(_tok)
            _q_parts = "|".join(filter(None, [nm, actor] + _q_tokens))
            if _q_vis == "private":
                meta["visibility"] = "private"
            sim_round.actions.append(SimulationAction(
                agent_id=actor, action_type=dec["action_type"],
                target_id=dec.get("target", ""), content=content,
                timestamp=datetime.now().isoformat(),
                metadata=meta,
            ))
            # D5: 量化模式写事件类别日志
            self._log_category_event(actor, dec["action_type"], round_number,
                                     dec.get("rationale", ""))
            # W4: 量化轮事件写入向量库动态表(仅主推演 persist_events=True；优化器隔离不写)
            if self._persist_events and self._preprocessor is not None:
                try:
                    # 修复（A5）：同叙事路径——嵌入 HTTP 调用 + 向量库写入
                    # offload 到线程池，避免阻塞事件循环上的并发智能体。
                    await asyncio.to_thread(
                        self._preprocessor.add_event_memory,
                        content=content, agent_id=actor,
                        round_number=round_number,
                        event_type=dec["action_type"], priority=0.5,
                        visibility=_q_vis, participants=_q_parts)
                except Exception as e:
                    # P3-2: 旧版 debug 级——量化模式事件记忆写入失败生产日志
                    # 默认不可见（嵌入服务故障时整场动态记忆缺失无迹可查）
                    logger.warning("[Simulator] 量化事件写入向量库失败: %s", e)
            # B+因果链: 量化轮写 Event 节点 + ACTED 边 + TARGETS/CAUSED(确定性数值归因)
            # 仅主推演 persist_events=True；优化器隔离不写。
            if self._persist_events and self.graph is not None:
                try:
                    _ts = datetime.now().isoformat()
                    _eid = f"evt-{uuid.uuid4().hex[:8]}"
                    _inters = inter_by_actor.get(actor, [])
                    _primary_tid = _inters[0]["target"] if _inters else ""
                    self.graph.add_event(_eid, content[:200], dec["action_type"], _ts, actor,
                                         round_number=round_number, target_id=_primary_tid,
                                         effect=delta_txt, driver=dec.get("driver", "llm"))
                    self.graph.add_acted(actor, _eid, dec["action_type"], _ts)
                    for _it in _inters:
                        for _metric, _amount in _it["deltas"].items():
                            self.graph.add_caused(_eid, _it["target"], _metric, float(_amount))
                except Exception as e:
                    # P3-2 同类观测性：生产日志默认可见的 warning——因果边
                    # 静默丢失会让因果图残缺无迹可查（旧版 debug 级）
                    logger.warning("[Simulator] 量化因果写入 Kuzu 失败: %s", e)
            evt_suffix = (f"［{alloc_txt}］" if alloc_txt else "") + (f"（{delta_txt}）" if delta_txt else "")
            self._append_event({
                "agent": actor, "agent_name": nm, "action": dec["action_type"],
                "content": content + evt_suffix,
                "round": round_number,
                # 与叙事路径对齐：事件历史带可见性+参与者，供
                # _event_visible_to / 知识传播 / 他方认知渲染过滤
                "visibility": _q_vis,
                "participants": _q_parts,
            })

        # ── 信息传播：将本轮事件按信任度分发至各 agent 知识队列 ──
        self._dispatch_events(round_number)

        # ── 共享反思闸门（量化模式：完整 P0-P2 六维反思）──
        if not hasattr(self, "_reflection_baselines"):
            self._reflection_baselines: dict[str, dict[str, float]] = {}
            self._last_reflection_round_n: dict[str, int] = {}
            import random as _random
            for agent in self.agents:
                self._last_reflection_round_n[agent.entity_id] = _random.randint(0, 2)

        from strategy_forge.core.llm_client import DeductionLLMClient as LLMClient
        from strategy_forge.core.providers import registry as _reg
        _rc = LLMClient()
        _max_conc = max(1, _reg.max_concurrent)
        _sem = asyncio.Semaphore(_max_conc)

        # D4-phase2: 并行纠错
        async def _q_correct_one(eid: str, remaining: list, agent, snapshots) -> None:
            async with _sem:
                for snap in snapshots:
                    if round_number - snap["round"] >= 1:
                        corrected = await self._reflect_correct(agent, snap, round_number, _rc)
                        if corrected:
                            self._replace_rule(agent, snap["raw_rule"], corrected)
                        self._log("simulation",
                            f"[D4纠错] {agent.name}: {snap['trigger']} (R{round_number})")
                    else:
                        remaining.append(snap)
                if remaining:
                    self._pending_corrections[eid] = remaining
                else:
                    self._pending_corrections.pop(eid, None)

        d4_tasks = []
        for eid, snapshots in list(self._pending_corrections.items()):
            agent = next((a for a in self.agents if a.entity_id == eid), None)
            if agent:
                remaining: list = []
                d4_tasks.append(_q_correct_one(eid, remaining, agent, snapshots))
        if d4_tasks:
            await asyncio.gather(*d4_tasks)

        # 主要反思循环：并行 + D2/D6.1 路由
        async def _q_reflect_one(agent) -> None:
            async with _sem:
                eid = agent.entity_id
                state = states.get(eid)
                # 修复（第二轮审计）：死实体跳过——旧版对已淘汰实体仍发起
                # 反思 LLM 调用（烧 token，产出的准则该实体永不消费）。
                # 与结算侧淘汰锁定（is_alive 守卫）口径一致。
                if state is not None and not re_engine.is_alive(state):
                    return
                reason = self._should_reflect(eid, round_number, state, re_engine)
                if reason is None:
                    return
                if reason == "关系网络变化":
                    await self._handle_relationship_change(agent, round_number, _rc)
                    return
                if "指标告急" in reason:
                    mode = "deep" if self._count_alarmed_metrics(state, re_engine) >= 2 else "emotional"
                    tag = "[深度重构]" if mode == "deep" else "[指标应激]"
                elif "内源" in reason:
                    mode = "internal"
                    tag = "[内源自省]"
                elif "模式" in reason:
                    mode = "strategic"
                    tag = "[模式预警]"
                else:
                    mode = "strategic"
                    tag = "[D2数值复盘]"
                result = await self._reflect_and_adapt(agent, round_number, _rc, mode=mode)
                # P1 修复：同 D1 处——无论是否产出新准则都更新反思冷却
                self._last_reflection_round_n[eid] = round_number
                # 基线随"无需调整"一并前移：模型已审视当前环境并作出判断，
                # 参照点推进，仅当产生新漂移才再触发条件1（旧版只在新增准则
                # 时前移：叙事模式持续漂移会每轮重触发且每次多返回"无需调整"，
                # 形成反思风暴白烧 token；量化模式 _narrative_env 静态，此改
                # 为语义对齐的无害 no-op）
                self._reflection_baselines[eid] = dict(self._narrative_env)
                self._log("simulation",
                    f"{tag} {agent.name}: {reason} → "
                    f"{'新增准则' if result else '无需调整'} (R{round_number})")

        reflect_tasks = [_q_reflect_one(a) for a in self.agents]
        await asyncio.gather(*reflect_tasks)

        # D6.2: 并行回溯悔悟
        if round_number > 0 and round_number % 5 == 0:
            async def _q_retrospect_one(agent) -> None:
                async with _sem:
                    await self._reflect_retrospect(agent, round_number, _rc)
            retro_tasks = [_q_retrospect_one(a) for a in self.agents]
            await asyncio.gather(*retro_tasks)

        # ── 情绪准则衰减 ──
        self._decay_rules(round_number)

        # 保存本轮关系网络快照供下轮对比
        # P2 修复：深拷贝——旧版浅拷贝与 _rel_context 共享内层 dict/list：
        # 下轮 _rel_context 被原位更新时 _prev_rel_map 跟着"变"，条件2
        # （关系网络变化）的对比恒为空 → ToM 更新永不触发
        import copy as _copy_rel
        self._prev_rel_map = _copy_rel.deepcopy(getattr(self, "_rel_context", {}))

        # 轮末快照(供报告/趋势) + 可选叙事解读
        sim_round.state_delta["states"] = {
            a.entity_id: {"name": a.name, "metrics": dict(states[a.entity_id].metrics),
                          "alive": re_engine.is_alive(states[a.entity_id])}
            for a in self.agents if a.entity_id in states
        }
        if self._enable_narrate:
            try:
                narration = await self._narrate_round(client, round_number, decisions, deltas)
                if narration:
                    sim_round.state_delta["narration"] = narration
            except Exception as e:
                logger.warning("[Simulator] 轮末叙事失败: %s", e)

        # Build dashboard snapshot for frontend
        sim_round.state_delta["snapshot"] = _build_state_snapshot(
            states, re_engine.thresholds(), self._event_history, round_number, re_engine)

        return sim_round

    async def _narrate_round(self, client: Any, round_number: int,
                             decisions: list[dict], deltas: dict) -> str:
        from strategy_forge.core.llm_client import Message

        from ._utils import extract_text
        lines = []
        for dec in decisions:
            actor = dec["actor_id"]
            agent = next((a for a in self.agents if a.entity_id == actor), None)
            nm = agent.name if agent else actor[:8]
            d = deltas.get(actor, {})
            chg = ", ".join(f"{k}{v:+.1f}" for k, v in d.items()) or "无显著变化"
            alloc = dec.get("actions") or None
            if alloc:
                budget = float(dec.get("budget", dec.get("intensity", 0.5)))
                act_txt = "资源分配 " + ", ".join(
                    f"{a.get('action_type', '')}{float(a.get('weight', 0)):.0%}"
                    + (f"(→{a.get('target')})" if a.get("target") else "")
                    for a in alloc
                ) + f"，总投入{budget:.1f}"
            else:
                act_txt = (f"采取 {dec['action_type']}(强度{dec.get('intensity', 0.5):.1f}) "
                           f"目标:{dec.get('target') or '—'}")
            lines.append(f"{nm} {act_txt}，数值变化: {chg}")
        prompt = (
                    f"将第 {round_number} 轮量化推演结果改写为一段生动简洁的态势叙事（200 字以内）。\n\n"
            "## 本轮各方行动与数值变化\n" + "\n".join(lines) + "\n\n"
            "## 示例\n"
            "输入：A国 发动进攻(强度0.8) 目标:B国，数值变化: A国strength-8,B国supply-15\n"
            "输出：A国以雷霆之势向B国边境发起猛攻，虽然自身消耗不小，但B国的后勤补给线遭受重创，前线的物资储备已降至警戒水平。\n\n"
            "只输出叙事段落，不要解释或列表。叙事只能基于上方列出的行动和数值变化，不得添加未发生的情节。"
        )
        resp = await client.chat([Message(role="user", content=prompt)],
                                 system="你是推演解说员，把数值变化翻译成简洁叙事。", temperature=0.3)
        return extract_text(resp).strip()[:300]


def _bulk_apply_deltas(
    states: dict[str, Any],
    deltas: dict[str, dict[str, float]],
    ranges: dict[str, Any],
    metric_names: list[str],
    round_number: int = 0,
    is_alive_fn: Any = None,
) -> None:
    """Bulk JIT delta application for large entity counts.

    与逐实体 apply_deltas 语义对齐：
    - 死实体(is_alive_fn 判定 False)跳过结算（淘汰锁定，防指标复活）
    - 无 range 的指标默认钳制 [0, 100]（旧版 ±1e12 与逐实体路径不一致）
    - 非零变化的指标写入 EntityState.history（旧版 bulk 路径丢 history，
      报告/回溯/审计在大实体数下拿不到任何增量记录）
    """
    from strategy_forge.engine._jit_utils import batch_apply_deltas

    entity_ids = list(states.keys())
    if not entity_ids:
        return
    n_entities = len(entity_ids)
    n_metrics = len(metric_names)
    metrics_arr = np.zeros((n_entities, n_metrics), dtype=np.float64)
    deltas_arr = np.zeros((n_entities, n_metrics), dtype=np.float64)
    lo_arr = np.full(n_metrics, 0.0, dtype=np.float64)
    hi_arr = np.full(n_metrics, 100.0, dtype=np.float64)

    alive_mask = [True] * n_entities
    if is_alive_fn is not None:
        for i, eid in enumerate(entity_ids):
            try:
                alive_mask[i] = bool(is_alive_fn(states[eid]))
            except Exception:
                alive_mask[i] = True

    # P2 修复：delta 键不在指标清单时一次性 warning——旧版静默丢弃这类键
    # （规则包产出错误/指标名拼写错 → 增量无声消失，排查全靠猜）。
    # 下划线前缀键是内部交互标记（如 _intel_exposed），本就不进指标，不报。
    if deltas and metric_names:
        _known_m = set(metric_names)
        _extra_keys: set[str] = set()
        for _eid in entity_ids:
            for _k in (deltas.get(_eid, {}) or {}):
                if _k not in _known_m and not _k.startswith("_"):
                    _extra_keys.add(_k)
        if _extra_keys:
            logger.warning("[bulk] 以下增量键不在规则包指标清单中，已忽略"
                           "（请检查规则包配置）: %s",
                           ", ".join(sorted(_extra_keys)[:8]))

    for i, eid in enumerate(entity_ids):
        st = states[eid]
        for m, name in enumerate(metric_names):
            metrics_arr[i, m] = float(st.metrics.get(name, 0.0))
            d = deltas.get(eid, {}).get(name, 0.0)
            deltas_arr[i, m] = float(d) if (d is not None and alive_mask[i]) else 0.0

    for m, name in enumerate(metric_names):
        rng = ranges.get(name, [0.0, 100.0])
        if rng and len(rng) >= 2:
            lo_arr[m] = float(rng[0])
            hi_arr[m] = float(rng[1])

    batch_apply_deltas(metrics_arr, deltas_arr, lo_arr, hi_arr)

    for i, eid in enumerate(entity_ids):
        if not alive_mask[i]:
            continue  # 死实体不回写（淘汰锁定）
        st = states[eid]
        for m, name in enumerate(metric_names):
            old_v = float(st.metrics.get(name, 0.0))
            new_v = float(metrics_arr[i, m])
            st.metrics[name] = new_v
            dv = new_v - old_v
            if dv != 0.0:
                st.history.append({"round": round_number, "metric": name,
                                   "old": round(old_v, 2), "delta": round(dv, 2),
                                   "new": round(new_v, 2)})
        if len(st.history) > 500:
            st.history = st.history[-500:]


def _build_state_snapshot(states: dict, thresholds: dict, event_history: list,
                          round_num: int, re_engine: Any) -> dict:
    """Build structured snapshot for frontend dashboard panel (no LLM)."""
    metrics_list = re_engine.metrics() if re_engine else []
    # Alerts: metrics within 20% of threshold
    alerts = []
    for st in states.values():
        if not hasattr(st, 'name'):
            continue
        for metric, threshold in thresholds.items():
            val = st.metrics.get(metric, 0)
            if val <= threshold * 1.2:
                severity = "critical" if val <= threshold else "warning"
                alerts.append({
                    "entity": getattr(st, 'name', '?'),
                    "metric": metric, "value": round(val, 1),
                    "threshold": threshold, "severity": severity,
                })
    alerts.sort(key=lambda a: a["value"] - a["threshold"])
    # Group stats by domain
    groups = {}
    for st in states.values():
        domain = getattr(st, "domain", "generic")
        if domain not in groups:
            groups[domain] = {"names": [], "metrics": {m: [] for m in metrics_list}}
        groups[domain]["names"].append(getattr(st, 'name', '?'))
        for m in metrics_list:
            groups[domain]["metrics"][m].append(st.metrics.get(m, 0))
    group_stats = {}
    for domain, data in groups.items():
        group_stats[domain] = {
            "count": len(data["names"]),
            "metrics": {m: round(np.mean(vals), 1) for m, vals in data["metrics"].items() if vals},
        }
    # Recent events
    recent = []
    for e in event_history[-3:]:
        recent.append({
            "agent": e.get("agent_name", "?"),
            "action": e.get("action", ""),
            "content": (e.get("content", "") or "")[:80],
            "round": e.get("round", round_num),
        })
    return {"alerts": alerts[:5], "groups": group_stats, "recent": recent,
            "round": round_num, "entity_count": len(states),
            "_thresholds": thresholds,
            "entities": [{k: v for k, v in {
                "name": getattr(st, 'name', '?'),
                "metrics": {m: round(st.metrics.get(m, 0), 1) for m in metrics_list},
                "alive": re_engine.is_alive(st) if re_engine else True,
            }.items() if v is not None and (k != "metrics" or isinstance(v, dict) and len(v) > 0)}
            for st in states.values() if hasattr(st, 'name')]}


def _parse_action_json(raw: str) -> dict[str, Any]:
    match = re.search(r"\{[\s\S]*\}", raw)
    if not match:
        return {}
    try:
        return json.loads(match.group(0))
    except json.JSONDecodeError:
        return {}
