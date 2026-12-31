"""Deduction Orchestrator — five-stage pipeline coordinator with pause/resume."""
from __future__ import annotations

import contextlib
import json as _json
import logging
import re as _re
import zlib
from collections.abc import Callable
from typing import Any

from strategy_forge.core.goal_utils import is_descriptive_goal as _is_descriptive_goal
from strategy_forge.core.token_counter import (
    _current_phase,
    _current_round,
    _current_session,
)
from strategy_forge.storage.graph_store import DeductionGraphStore
from strategy_forge.storage.session_store import SessionStore

from .models import (
    DeductionAgentProfile,
    DeductionPhase,
    DeductionSession,
    EntityState,
    SessionStatus,
    SimulationRound,
)

logger = logging.getLogger(__name__)

# 实体质量预检：已知的拒收类型（参考 ontology 强制注入类型 + entity_registry 硬规则）
_PRECheck_DISCARD_TYPES = frozenset({
    "地理区域", "经济指标", "军事装备", "战略资源", "基础设施",
    "Location", "地理区域(非决策主体)",
})
# 预检排除关键词：实体名称包含这些词时，静默跳过不告警
_PRECheck_SKIP_KW = frozenset({
    "军", "舰队", "战区", "导弹", "航母", "驱逐舰",  # 军事编制
    "部", "委", "局", "白宫", "五角大楼", "央行",     # 政府部门
    "公约", "协定", "协议", "条令",                     # 文档/协议
})

_SEED_NAME_STRIP_RE = _re.compile(r'[\s\u3000""\'\'\"\"\'\'()\[\]（）【】《》、,，.。·\-_—–]+')

# 快速模式（P2 轻量推演档）：轮次与智能体数量双封顶 + 强制单动作，
# 用覆盖度换 token 成本（模拟阶段占全程 token ~81%，轮数×智能体数是
# 主要乘数）。config.quick_mode=true 开启；轮次封顶会持久化到 config，
# 暂停恢复/前端轮次显示与实际推演轮数保持一致。
_QUICK_MAX_ROUNDS = 5
_QUICK_MAX_AGENTS = 8

# 自适应轮数（前端轮数设定已移除，轮数从"用户参数"降级为"安全上限+收敛早停"）：
# _ADAPTIVE_MAX_ROUNDS——有目标会话的上限：收敛检查自第
#   _FIRST_CONV_CHECK_ROUND 轮起每轮判定一次，核心问题已有明确答案即
#   提前收束，实际轮数由收敛判定决定（1-100 自适应）。
# _ADAPTIVE_NOGOAL_MAX——无目标会话的兜底上限：收敛检查依赖目标锚点，无目标
#   会话没有收敛信号（resume 的旧版无目标会话、pre-goal 提交失败边缘情况可能
#   落入此分支），跑满 _ADAPTIVE_MAX_ROUNDS 会是 token 黑洞，给小探索预算。
_ADAPTIVE_MAX_ROUNDS = 100
_ADAPTIVE_NOGOAL_MAX = 20

# ── 每轮收敛判定 ──
# 旧版每 conv_interval 轮（3-10 轮）才判定一次：目标早已收敛也要空转到下一
# 检查点才收束，上限提到 100 后空转浪费同比放大；且 interval 与 total_rounds
# 联动（total_rounds//10），大轮数会话每 10 轮才判一次，系统性错过早收窗口。
# 现自第 _FIRST_CONV_CHECK_ROUND 轮起每轮判定（保留前 2 轮观察——早期事件
# 信息过少，裁判判定噪声大），判定通过且经确认闸门复核后收束（见下）。
_FIRST_CONV_CHECK_ROUND = 3

# ── 收敛确认闸门 ──
# 单次"resolved"判定可能是裁判噪声：实测同材料三次推演 3/13/17 轮早停，
# 其中 3 轮会话首次检查即通过（checks=1），报告覆盖度明显单薄（39 个行动）。
# 现要求连续 _CONV_CONFIRM_STREAK 次判定一致通过才收束——一次性利好信号
# 仅作记录，下一轮复核；代价至多一轮，换取对假阳性收敛的稳健性。
_CONV_CONFIRM_STREAK = 2

# 导演反馈节流：每轮判定下若每次失败都注入会刷屏事件记忆（100 轮会话 ≈ 100
# 条高优先干预，淹没 agents 自身事件、干扰正常推演）。注入节流为每
# _DIRECTOR_FEEDBACK_EVERY 轮一次；_goal_last_gap 仍每轮更新（报告缺口
# 展示不受节流影响）。
_DIRECTOR_FEEDBACK_EVERY = 5

# 终局倒计时压力（收敛强化 L2）：最后 _COUNTDOWN_WINDOW 轮窗口起点注入期限指令
# （国际象棋读秒效应）——agents 不知道截止日临近而持续漂移/观望，"到上限仍
# 未收敛"概率上升；期限指令推动决定性行动/立场定局，在上限前收束局势。
# 仅在窗口起点注入一次，避免事件记忆刷屏。
_COUNTDOWN_WINDOW = 10

# ── 收敛判据阶梯放宽（收敛强化 L1）──
# 旧版裁判判据恒定：第 10 轮与第 90 轮用同一严格标准——问题本身难判或判据
# 偏严时每次检查都失败，推演烧到上限仍无结论。现按已运行轮数递进
# 放宽，把"永不收敛"变成"带限定词的早期收敛"（结论自带"方向性判断"限定
# 词，报告如实呈现）：≤30 轮严格判据（真摊牌尽早赢）；31-50 轮方向性结论；
# 51 轮起趋势+立场（最宽）。
# 定档依据是已运行轮数而非失败检查次数：每轮判定下检查次数 ≈ 轮数-2，且
# 暂停/恢复后检查次数清零重计而轮数不清零——轮数口径跨 resume 稳定。
_CONVERGE_STRICT_ROUNDS = 30
_CONVERGE_RELAXED_ROUNDS = 50


def _convergence_criteria(pre_goals: list[str], round_no: int) -> tuple[str, str, str]:
    """按目标类型与已运行轮数返回 (criterion, example, tier_note)。

    tier_note 为空串 = 严格判据（原行为）；非空 = 放宽判据，随裁判 prompt
    注入并说明放宽原因（对裁判透明，避免其无视放宽意图继续套用严格标准）。
    """
    descriptive = _is_descriptive_goal(pre_goals)
    if round_no <= _CONVERGE_STRICT_ROUNDS:
        # 严格判据：描述性/预测型不强求"摊牌"（足以明确可辩护即收敛），
        # 竞争型要求决定性力量对比变化
        if descriptive:
            criterion = (
                "这是描述性/预测型推演：只要事件序列已足以对核心问题给出明确、可辩护的判断"
                "（如明确的趋势走向、格局结论、关键各方的立场定局），即判定为已收敛；"
                "不要求出现胜负裁决、某方被淘汰或压倒性军事胜利。\n"
                "局势仍混沌、各方立场未明、缺乏支撑判断的关键事件时判定为未收敛。"
            )
            example = ('已收敛：{"resolved": true, "verdict": "中东局势已明确走向阵营对抗：A国与B国'
                       '公开决裂并军事对峙，C国选边站队。关键依据：[事件5]的断交+[事件12]的军援"}\n')
        else:
            criterion = (
                "只有当事件序列显示出决定性的力量对比变化（如某方掌握了压倒性筹码、对手被淘汰或屈服）"
                "时才判定为已收敛；局势仍胶着、各方仅在试探或表态时判定为未收敛。"
            )
            example = ('已收敛：{"resolved": true, "verdict": "A公司通过价格战+收购完成市场垄断，'
                       '竞争对手C已退出。关键依据：[事件5]的降价+[事件12]的收购"}\n')
        return criterion, example, ""
    if round_no <= _CONVERGE_RELAXED_ROUNDS:
        criterion = (
            "核心问题已经多轮严格判定仍未收敛，现采用方向性判断判据："
            "只要事件序列已足以对核心问题给出可辩护的方向性结论（明确趋势、各方强弱对比、"
            "立场走向），即判定为已收敛，结论须以'方向性判断：'开头并说明关键依据；"
            "局势仍完全混沌、连方向性判断都给不出时判定为未收敛。"
        )
        example = ('已收敛：{"resolved": true, "verdict": "方向性判断：A公司已占据明显优势，'
                   '竞争对手C已收缩。关键依据：[事件5]价格战+[事件12]收购"}\n')
        return criterion, example, f"放宽判据（已经 {round_no} 轮仍未收敛）"
    criterion = (
        "核心问题已经多轮判定仍未收敛，现采用最宽判据：只要事件序列能给出明确趋势判断"
        "及主要各方的立场/态势，即判定为已收敛，结论须以'方向性判断：'开头并说明依据与置信度；"
        "仅当事件几乎空白或与核心问题完全无关时才判定为未收敛。"
    )
    example = ('已收敛：{"resolved": true, "verdict": "方向性判断（置信度中）：局势已走向阵营对抗，'
               '虽未完全定局。关键依据：[事件3]断交+[事件8]军援"}\n')
    return criterion, example, f"最宽判据（已经 {round_no} 轮仍未收敛）"


def _norm_seed_name(name: str) -> str:
    """种子实体名归一化：lower + 去空白/装饰标点（与 rule_engine._norm_entity_name 同构）。"""
    return _SEED_NAME_STRIP_RE.sub('', str(name or '').lower())


# ── 描述性/预测型目标判定 ──
# 判定逻辑归位 core.goal_utils.is_descriptive_goal（与评估层 deduction_eval
# 共用，避免 evaluator→orchestrator 循环导入）；顶部以 _is_descriptive_goal
# 别名导入，编排器内调用点与既有测试导入路径不变。


def _rounds_to_json(rounds: list[SimulationRound]) -> list[dict[str, Any]]:
    """SimulationRound 列表 → JSON 安全结构（暂停快照持久化用）。

    修复（P2）：暂停快照此前不存已完成轮次 → 恢复后报告只见 resume 后
    轮次，暂停前的推演内容全部丢失。state_delta（states/narration/
    snapshot）均为纯 JSON 类型，直接保留。
    """
    out: list[dict[str, Any]] = []
    for r in rounds or []:
        try:
            rn = int(getattr(r, "round_number", 0) or 0)
        except (TypeError, ValueError):
            continue
        actions: list[dict[str, Any]] = []
        for a in (getattr(r, "actions", None) or []):
            meta = getattr(a, "metadata", None)
            actions.append({
                "agent_id": str(getattr(a, "agent_id", "") or ""),
                "action_type": str(getattr(a, "action_type", "") or ""),
                "target_id": str(getattr(a, "target_id", "") or ""),
                "content": str(getattr(a, "content", "") or ""),
                "metadata": dict(meta) if isinstance(meta, dict) else {},
                "timestamp": str(getattr(a, "timestamp", "") or ""),
            })
        sd = getattr(r, "state_delta", None)
        out.append({"round_number": rn, "actions": actions,
                    "state_delta": dict(sd) if isinstance(sd, dict) else {}})
    return out


def _rounds_from_json(raw: Any) -> list[SimulationRound]:
    """暂停快照中的 rounds 结构 → SimulationRound 列表（非法条目静默跳过）。"""
    from .models import SimulationAction
    out: list[SimulationRound] = []
    if not isinstance(raw, list):
        return out
    for item in raw:
        if not isinstance(item, dict):
            continue
        try:
            rn = int(item.get("round_number", 0))
        except (TypeError, ValueError):
            continue
        actions: list[SimulationAction] = []
        for a in (item.get("actions") or []):
            if not isinstance(a, dict):
                continue
            meta = a.get("metadata")
            actions.append(SimulationAction(
                agent_id=str(a.get("agent_id", "") or ""),
                action_type=str(a.get("action_type", "") or ""),
                target_id=str(a.get("target_id", "") or ""),
                content=str(a.get("content", "") or ""),
                metadata=dict(meta) if isinstance(meta, dict) else {},
                timestamp=str(a.get("timestamp", "") or ""),
            ))
        sd = item.get("state_delta")
        out.append(SimulationRound(round_number=rn, actions=actions,
                                   state_delta=dict(sd) if isinstance(sd, dict) else {}))
    return out


def match_seed_metrics(
    seed_metrics: dict[str, dict[str, float]],
    agent_names: list[str],
) -> tuple[dict[str, dict[str, float]], list[str], list[str]]:
    """把 LLM 提取的种子指标模糊匹配到智能体名。

    精确 → 归一化 → 唯一包含匹配。返回 (matched[agent_name]=metrics,
    未匹配的 seed 名列表, 无种子数据的 agent 名列表)。
    旧版仅做 seed_metrics.get(a.name) 精确匹配，LLM 输出的名称变体
    （括号/别名/空格）会静默回退规则包默认值，初始优劣势全部丢失。
    """
    norm_to_agent: dict[str, str] = {}
    for nm in agent_names:
        norm_to_agent.setdefault(_norm_seed_name(nm), nm)

    matched: dict[str, dict[str, float]] = {}
    unmatched_seeds: list[str] = []
    for sname, smetrics in seed_metrics.items():
        key = _norm_seed_name(sname)
        agent = norm_to_agent.get(key)
        if agent is None:
            hits = [a for k, a in norm_to_agent.items()
                    if k and len(k) >= 2 and (k in key or key in k)]
            agent = hits[0] if len(hits) == 1 else None
        if agent is not None and agent not in matched:
            matched[agent] = smetrics
        elif agent is None:
            unmatched_seeds.append(sname)
    missing_agents = [nm for nm in agent_names if nm not in matched]
    return matched, unmatched_seeds, missing_agents


def _precheck_entity_quality(graph, preprocessor, log_fn) -> None:
    """实体质量预检：对高频实体检查类型合理性 + 行动证据覆盖率。

    在 Phase 2 图谱构建完成后、Phase 2.5 情报整理前调用。
    仅输出日志，不修改数据。
    """
    try:
        # 修复（P3）：改用公开 query() API（含连接守卫），不再穿透 graph._conn
        rows = graph.query(
            f"MATCH (e:{graph.NODE_TABLE}) RETURN e.name, e.type, e.description"
        )
    except Exception as e:
        logger.warning("[Precheck] 图谱查询失败: %s", e)
        return

    entities: list[dict] = [
        {"name": r[0], "type": r[1], "desc": r[2] or ""} for r in rows
    ]

    if not entities:
        return

    # 获取频次数据
    freq_map: dict[str, int] = {}
    if preprocessor and getattr(preprocessor, "result", None):
        freq_map = getattr(preprocessor.result, "entity_frequencies", {}) or {}

    suspicious: list[str] = []
    high_freq_no_action: list[str] = []

    for e in entities:
        name = str(e.get("name", "") or "").strip()
        etype = str(e.get("type", "") or "").strip()
        desc = str(e.get("desc", "") or "").strip()
        freq = freq_map.get(name, 0)

        # 检查1：高频实体类型属于拒收类型
        if (freq >= 3 and etype in _PRECheck_DISCARD_TYPES
                and not any(kw in name for kw in _PRECheck_SKIP_KW)):
            suspicious.append(f"{name}(type={etype}, freq={freq})")

        # 检查2：高频实体但描述中无行动动词（描述为空或仅含静态词）
        if freq >= 5 and etype not in _PRECheck_DISCARD_TYPES:
            action_kw = ("制裁", "攻击", "签署", "宣布", "部署", "发动",
                          "制裁", "出口", "进口", "限制", "投资", "谈判")
            if not desc or not any(kw in desc for kw in action_kw):
                high_freq_no_action.append(f"{name}(freq={freq})")

    if suspicious:
        log_fn("graph",
               f"预检: {len(suspicious)} 个高频实体归类可能不当 → {', '.join(suspicious[:8])}")
    if high_freq_no_action:
        log_fn("graph",
               f"预检: {len(high_freq_no_action)} 个高频实体描述缺少行动证据 → {', '.join(high_freq_no_action[:8])}")

    if not suspicious and not high_freq_no_action:
        logger.info("[Precheck] 实体质量预检通过 (n=%d)", len(entities))


class _PhaseCancelledError(Exception):
    """用户取消推演（非错误，应持久化进度为 paused）。"""


class DeductionOrchestrator:

    def __init__(
        self,
        session: DeductionSession,
        graph: DeductionGraphStore,
        session_store: SessionStore,
        logger_fn: Callable[[str, str], None] | None = None,
        cancel_event: Any = None,
        round_callback: Callable[[int, int], None] | None = None,
        resume_start_round: int = 0,
        fsm_override_store: dict | None = None,
    ) -> None:
        self.session = session
        self.graph = graph
        self.store = session_store
        self._log = logger_fn or (lambda p, m: None)
        self._cancel = cancel_event
        self._round_callback = round_callback
        self._resume_start_round = resume_start_round
        # 暂停恢复时 _resume_from_pause 缓存的快照（供 phase4 用；新推演为 None）
        self._resume_snapshot: dict[str, Any] | None = None
        # 已完成轮次（phase4 逐轮追加；暂停快照据此持久化，恢复后报告不丢前段）
        self._simulation_rounds: list[SimulationRound] = []
        self._fsm_override_store = fsm_override_store if fsm_override_store is not None else {}
        # 实体注册中心引用（phase3 构建后存下；phase5 报告需要其频次/保留理由）
        self._entity_registry: Any | None = None
        # 量化模式状态（rule_engine 非空即量化）
        self._rule_engine: Any = None
        self._states: dict[str, Any] = {}
        self._engine: Any = None  # SimulationEngine 引用，供暂停时导出暂态
        self._enable_narrate: bool = True
        self._enable_multi_action: bool = False
        self._max_actions: int = 3
        self._quick_mode: bool = False
        self._goal_resolution: str = ""
        # 锚点收敛痕迹（随报告落盘供前端展示"核心锚点收敛了吗、结论是什么"）：
        # 是否收敛 / 收敛轮次 / 判定次数 / 最近一次未收敛检查的缺口描述
        self._goal_converged: bool = False
        self._goal_converged_round: int = 0
        self._goal_check_count: int = 0
        self._goal_resolved_streak: int = 0  # 连续 resolved 判定计数（确认闸门）
        self._goal_last_gap: str = ""
        # 上限兜底方向性裁决（收敛强化 L3）：推演到上限仍未收敛时追加一次
        # 最宽判据裁决，报告呈现"方向性结论"而非只有"未收敛+缺口"
        self._best_effort: bool = False
        self._best_effort_confidence: str = ""
        # P2: 书籍模式（book_id 非空）——本体/图谱/情报在书籍摄入时已完成，
        # 会话启动时只物化资产（引擎已复制图目录），跳过重复摄入
        self._book_id: str = str(getattr(session, "book_id", "") or "")

    async def run(self) -> DeductionSession:
        import time as _time

        session_id = self.session.id
        _current_session.set(session_id)
        _total_start = _time.time()
        _phase_times: dict[str, float] = {}

        async def _timed_phase(name: str, fn):
            t0 = _time.time()
            await fn()
            dt = _time.time() - t0
            _phase_times[name] = dt
            self._log("orchestrator", f"阶段 {name} 耗时 {dt:.1f}s")

        try:
            # 修复（第二轮审计）：恢复判定改为「快照存在 或 轮号 > 0」——
            # ① 旧版仅看 resume_start_round：第 0 轮暂停（current_round=0）
            #    后 resume 会重跑 phase1-3（重建图谱/智能体，烧大量 token
            #    且 LLM 非确定性可能产出不同图谱）；
            # ② failed 会话的失败恢复同走此路径（异常处理器已存进度快照）。
            _rcfg = (self.store.get(session_id) or {}).get("config_json", {}) or {}
            if isinstance(_rcfg, str):
                try:
                    _rcfg = _json.loads(_rcfg)
                except Exception:
                    _rcfg = {}
            # 快速模式（P2）：读取标志 + 轮次封顶并持久化——config 与会话行
            # 同写，暂停恢复（恢复路径不再跑 phase1）与前端轮次显示与实际
            # 推演轮数保持一致
            self._quick_mode = bool(isinstance(_rcfg, dict) and _rcfg.get("quick_mode"))
            if self._quick_mode and isinstance(_rcfg, dict):
                try:
                    _tr = int(_rcfg.get("total_rounds", 10) or 10)
                except (TypeError, ValueError):
                    _tr = 10
                _capped = min(_tr, _QUICK_MAX_ROUNDS)
                if _capped != _tr:
                    _rcfg["total_rounds"] = _capped
                    try:
                        self.store.update(session_id, total_rounds=_capped,
                                          config_json=_json.dumps(_rcfg, ensure_ascii=False))
                    except Exception as _e:
                        logger.warning("[Orchestrator] 快速模式轮次封顶持久化失败: %s", _e)
                    self.session.total_rounds = _capped
                    self._log("orchestrator",
                              f"快速模式: 轮次 {_tr} → {_capped}（封顶 {_QUICK_MAX_ROUNDS} 轮）")
            _has_snapshot = bool(isinstance(_rcfg, dict) and _rcfg.get("state_snapshot"))
            # P1 修复：早期取消（phase4 尚未跑完）时 state_snapshot 为空，但
            # 图谱/智能体已持久化——旧版恢复判定只看快照内容 → resume 必然
            # 全量重跑 phase1-3（白烧本体/抽取/归一化/人设 token，LLM 非确定
            # 性产出不同图谱，且旧向量数据被重复追加）。现 paused/failed 会话
            # 只要图中有智能体也走恢复路径（图中无智能体才全量重跑）。
            _can_resume = self._resume_start_round > 0 or _has_snapshot
            if not _can_resume and self.session.status in (
                    SessionStatus.PAUSED, SessionStatus.FAILED):
                try:
                    _can_resume = bool(self.graph.get_agents())
                except Exception as _ge:
                    logger.warning("[Orchestrator] 恢复检测读取图谱智能体失败: %s", _ge)
            if _can_resume:
                await self._resume_from_pause()
            else:
                for phase_name, phase_fn in [
                    ("ontology", self._phase1_ontology),
                    ("quantify", self._phase1_5_quantify),
                    ("graph", self._phase2_graph),
                    ("agents", self._phase3_agents),
                ]:
                    await _timed_phase(phase_name, phase_fn)
            await _timed_phase("simulation", self._phase4_simulation)
            await _timed_phase("report", self._phase5_report)

            _total = _time.time() - _total_start
            _sum_phases = sum(_phase_times.values())
            _detail = " | ".join(f"{k}={v:.1f}s" for k, v in _phase_times.items())
            if abs(_total - _sum_phases) > 5.0:
                _detail += f" | 阶段合计={_sum_phases:.1f}s"
            self._log("orchestrator", f"五阶段完成，总耗时 {_total:.1f}s | {_detail}")

            self.store.update(session_id, status=SessionStatus.COMPLETE.value,
                              phase=DeductionPhase.COMPLETE.value)
            self._clear_state_snapshot(session_id)
            self.store.prune_logs(session_id)
            if getattr(self, "_preprocessor", None) is not None:
                self._preprocessor.close()
        except _PhaseCancelledError:
            _total = _time.time() - _total_start
            # P1 修复：快照保存必须异常保护——旧版裸调用：序列化/落库抛错
            # （SQLite 锁、快照含不可序列化值）时异常从 except 块向外传播，
            # 会话停留 SIMULATING/REPORTING 无法再启动（start 守卫拒绝、
            # 只能强删手工救）。失败时兜底置 PAUSED 让用户至少能再点恢复。
            try:
                self._save_pause_snapshot(session_id)
                self._log("orchestrator", f"推演已暂停（运行 {_total:.1f}s），进度已保存")
            except Exception as _se:
                logger.exception("[Orchestrator] 暂停快照保存失败: %s", _se)
                try:
                    self.store.update(session_id, status=SessionStatus.PAUSED.value)
                except Exception:
                    logger.exception("[Orchestrator] 兜底写入 PAUSED 状态也失败")
                self._log("orchestrator",
                          f"推演已暂停（运行 {_total:.1f}s），⚠ 进度快照保存失败: {_se}")
        except Exception as e:
            _total = _time.time() - _total_start
            logger.exception("[Deduction] Pipeline failed: %s", e)
            # 修复（第二轮审计）：失败路径也保存进度快照——推演中途的
            # 瞬时故障（LLM 断连/网络抖动）旧版会丢弃全部已完成轮次与
            # 量化状态，用户只能从头重跑。存快照后可在修复 LLM 服务后
            # 点「继续推演」从断点恢复（resume 已支持 failed 状态）。
            # 注意顺序：_save_pause_snapshot 内部置 PAUSED，随后 FAILED
            # 覆盖为终态，快照保留在 config_json 中。
            if self._simulation_rounds or getattr(self, "_states", None):
                try:
                    self._save_pause_snapshot(session_id)
                except Exception:
                    logger.warning("[Orchestrator] 失败快照保存失败（忽略）",
                                   exc_info=True)
            self.store.update(session_id, status=SessionStatus.FAILED.value,
                              error=str(e)[:500])
            self._log("orchestrator", f"推演失败（运行 {_total:.1f}s）: {e}")
        return self.session

    def _check_cancel(self) -> None:
        if self._cancel is not None and self._cancel.is_set():
            raise _PhaseCancelledError()

    def _save_pause_snapshot(self, session_id: str) -> None:
        """Serialize in-memory state (EntityState metrics/history/delays + engine transient state)."""
        snapshot: dict[str, Any] = {}
        states = getattr(self, "_states", None)
        if states:
            snapshot["states"] = {
                eid: {
                    "id": st.id,
                    "name": getattr(st, "name", eid),
                    "domain": getattr(st, "domain", ""),
                    "metrics": dict(getattr(st, "metrics", {})),
                    # 修复（P2）：截断对齐 EntityState.history 内存上限 500
                    # （旧版 [-100:] → 恢复后永久丢 400 条增量记录）
                    "history": getattr(st, "history", [])[-500:],
                    "pending_delays": getattr(st, "_pending_delays", []),
                }
                for eid, st in states.items()
            }
        # 修复（P2）：保存已完成轮次——旧版不存 → 恢复后报告只见 resume
        # 后轮次，暂停前的推演内容（事件/动作/状态演化）全部丢失
        prev_rounds = getattr(self, "_simulation_rounds", None)
        if prev_rounds:
            try:
                snapshot["rounds"] = _rounds_to_json(prev_rounds)
            except Exception as e:
                logger.warning("[Orchestrator] 轮次快照序列化失败（跳过）: %s", e)
        # 保存引擎暂态（事件历史、情报队列、人格日志、环境状态等）
        engine = getattr(self, "_engine", None)
        if engine is not None:
            snapshot["engine"] = engine.get_state()
        data = self.store.get(session_id)
        cfg = (data or {}).get("config_json", {}) or {}
        if isinstance(cfg, str):
            cfg = _json.loads(cfg)
        cfg["state_snapshot"] = snapshot
        self.store.update(session_id, config_json=_json.dumps(cfg, ensure_ascii=False),
                          status=SessionStatus.PAUSED.value)

    @staticmethod
    def _load_state_snapshot(cfg: dict[str, Any]) -> dict[str, Any] | None:
        return cfg.get("state_snapshot")

    def _clear_state_snapshot(self, session_id: str) -> None:
        data = self.store.get(session_id)
        cfg = (data or {}).get("config_json", {}) or {}
        if isinstance(cfg, str):
            cfg = _json.loads(cfg)
        if "state_snapshot" in cfg:
            del cfg["state_snapshot"]
            self.store.update(session_id, config_json=_json.dumps(cfg, ensure_ascii=False))

    async def _resume_from_pause(self) -> None:
        """从 paused/failed 状态续推：恢复内存态，跳过 Phase 1-3。"""
        _current_phase.set("resume")
        # 修复（第二轮审计）：failed 会话也走恢复路径——日志区分来源，
        # 避免用户看到"从暂停点恢复"却明明是失败会话而困惑
        _from_failed = self.session.status == SessionStatus.FAILED
        self._log("orchestrator",
                  f"从{'失败' if _from_failed else '暂停'}点恢复推演...")
        data = self.store.get(self.session.id)
        cfg = (data or {}).get("config_json", {}) or {}
        if isinstance(cfg, str):
            cfg = _json.loads(cfg)

        # 1. 恢复配置参数
        self._enable_narrate = bool(cfg.get("enable_narrate", True))
        self._enable_multi_action = bool(cfg.get("enable_multi_action", False))
        try:
            self._max_actions = int(cfg.get("max_actions", 3))
        except (TypeError, ValueError):
            self._max_actions = 3
        self._weather = str(cfg.get("weather", "") or "").strip()
        self._terrain = str(cfg.get("terrain", "") or "").strip()
        # 快速模式：恢复路径与 _phase1_5_quantify 同语义强制单动作
        if self._quick_mode:
            self._enable_multi_action = False
            self._max_actions = 1

        # 2. 恢复规则包
        domain = (cfg.get("domain") or "").strip()
        custom = cfg.get("custom_rules")
        if domain and domain != "narrative":
            from .rule_engine import RuleEngine
            try:
                if domain == "custom" and custom:
                    self._rule_engine = RuleEngine.from_custom(custom)
                else:
                    self._rule_engine = RuleEngine.from_domain(domain)
                self._log("orchestrator",
                          f"恢复规则包: {self._rule_engine.pack.get('display_name', domain)}")
            except Exception as e:
                logger.warning("[Orchestrator] 规则包恢复失败，回退叙事: %s", e)
                self._rule_engine = None
                # 修复（P1-3）：模式降级必须用户可见——旧版仅 logger.warning，
                # 用户侧表现为"暂停恢复后悄悄从量化变叙事、已推轮次数值作废"
                self._log("orchestrator",
                          f"⚠ 规则包恢复失败（{e}），本次恢复降级为叙事模式，"
                          f"已推轮次的量化指标将不再延续")

        # 3. 恢复预处理器 (挂载已有向量表)
        from strategy_forge.core.config import config as forge_config

        from .preprocessor import DeductionPreprocessor
        self._preprocessor = DeductionPreprocessor(
            workspace_root=forge_config.project_root,
            session_id=self.session.id,
        )
        # P0 修复：非书籍会话恢复也必须挂载已有向量表——旧版只构造
        # DeductionPreprocessor 不挂载：_table/_event_table/_result 全为 None，
        # 恢复后原文召回恒空、事件记忆写入被静默丢弃、干预指令不可读不可写
        # （下方书籍分支有 attach_chunk_table，此处是漏配对修复）。
        if not self._book_id:
            try:
                if self._preprocessor.attach_chunk_table(
                        f"deduction_chunks_{self.session.id}", rebuild_result=True):
                    self._log("orchestrator",
                              "恢复：已挂载会话 chunk/事件表（原文召回与事件记忆恢复）")
                else:
                    self._log("orchestrator",
                              "⚠ 未找到会话 chunk 表，恢复后原文召回与事件记忆不可用")
            except Exception as _e:
                logger.warning("[Orchestrator] 恢复挂载表失败: %s", _e)
                self._log("orchestrator", f"⚠ 恢复挂载表失败（{_e}），原文召回降级")
        self._pre_goals = cfg.get("pre_goals", [])

        # 3.5 P2/P3: 书籍模式恢复——重挂书籍 chunk 表 + 重建预处理结果 +
        # 重载角色情报（旧版不挂载 → 恢复后原文召回全失、兜底重建注册中心
        # 时无别名/频次数据，且分支点章节无从解析）
        self._intel_list: list[dict] = []
        if self._book_id:
            from .book_ingest import load_book_meta
            from .preprocessor import PreprocessResult

            book_dir = forge_config.deduction_data_dir / "books" / self._book_id
            meta = load_book_meta(book_dir) or {}
            table_name = meta.get("chunk_table") or f"book_chunks_{self._book_id}"
            if not self._preprocessor.attach_chunk_table(table_name):
                self._log("orchestrator",
                          f"⚠ 书籍 chunk 表不可用（{table_name}），恢复后原文召回降级")
            aliases = {k: set(v or [])
                       for k, v in (meta.get("entity_aliases") or {}).items()}
            self._preprocessor.set_result(PreprocessResult(
                session_id=self.session.id,
                chunks=[],
                high_freq_entities={},
                low_freq_entities={},
                entity_aliases=aliases,
                total_chunks=int(meta.get("total_chunks") or 0),
                total_entities=len(aliases),
                entity_frequencies=dict(meta.get("entity_frequencies") or {}),
                entity_chunk_coverage=dict(meta.get("entity_chunk_coverage") or {}),
                chapters=list(meta.get("chapters") or []),
            ))
            intel_path = book_dir / "intel.json"
            if intel_path.exists():
                try:
                    self._intel_list = (
                        _json.loads(intel_path.read_text(encoding="utf-8")).get("intel")
                        or [])
                except Exception as e:
                    logger.warning("[Orchestrator] 书籍 intel 读取失败（降级）: %s", e)

        # 4. 从 Kuzu 图恢复 Agent 列表（画像已持久化，免去重新调用 LLM）
        self._agents = []
        try:
            stored_agents = self.graph.get_agents()
        except Exception as e:
            logger.warning("[Orchestrator] 读取已存智能体失败: %s", e)
            stored_agents = []
        if stored_agents:
            self._log("orchestrator", f"从图谱恢复 {len(stored_agents)} 个智能体（复用已存画像）")
            # 预先查询实体类型映射，供恢复时填充 entity_type
            type_map: dict[str, str] = {}
            try:
                erows = self.graph.query(
                    f"MATCH (e:{self.graph.NODE_TABLE}) RETURN e.id, e.type")
                type_map = {r[0]: r[1] for r in erows if r[0] and r[1]}
            except Exception:
                logger.warning("[Orchestrator] 恢复智能体时实体类型查询失败")
                pass
            for a in stored_agents:
                try:
                    goals = _json.loads(a.get("goals") or "[]")
                except (ValueError, TypeError):
                    goals = []
                self._agents.append(DeductionAgentProfile(
                    entity_id=a.get("id", ""),
                    name=a.get("name", ""),
                    persona=a.get("persona", ""),
                    background=a.get("background", ""),
                    goals=goals if isinstance(goals, list) else [],
                    entity_type=type_map.get(a.get("id", ""), ""),
                ))
            self.session.agent_count = len(self._agents)
        else:
            # 兜底: 图中无 Agent 节点(旧会话/损坏)时才重建, 会重新调用 LLM
            self._log("orchestrator", "图谱中无已存智能体，重新生成...")
            try:
                from .agent_factory import create_agents_from_graph
                from .entity_registry import build_registry
                entity_registry = await build_registry(
                    graph=self.graph,
                    preprocessor=getattr(self, "_preprocessor", None),
                    intel_list=getattr(self, "_intel_list", None) or None,
                    source_material=self.session.source_material,
                    domain=getattr(self._rule_engine, "domain", "") if self._rule_engine else "",
                    log_fn=self._log,
                )
                # 与 phase3 主路径一致：存引用供 phase5 报告使用
                self._entity_registry = entity_registry
                agents = await create_agents_from_graph(
                    graph=self.graph,
                    source_material=self.session.source_material,
                    log_fn=self._log,
                    preprocessor=self._preprocessor,
                    domain=getattr(self._rule_engine, "domain", "") if self._rule_engine else "",
                    entity_registry=entity_registry,
                    max_tier1=_QUICK_MAX_AGENTS if self._quick_mode else None,
                )
                self._agents = agents
                self.session.agent_count = len(agents)
            except Exception as e:
                logger.warning("[Orchestrator] 智能体重建失败: %s", e)
                # 修复（P1-E5/P2-13）：0 智能体不得静默进入模拟——旧版仅
                # warning 后 _agents=[] 继续跑，产出"零动作"空报告且状态标
                # complete，用户无从得知根因。现显式失败（对照优化器
                # optimizer.py 的同语义 raise）。
                raise RuntimeError(
                    f"恢复推演时智能体重建失败，且图谱中无已存智能体：{e}") from e
            if not self._agents:
                raise RuntimeError(
                    "恢复推演失败：图谱与重建均未产生任何智能体"
                    "（种子材料可能不含可识别的博弈主体）")

        # 5. 恢复量化状态 (EntityState metrics / history / pending delays)
        snapshot = self._load_state_snapshot(cfg)
        # 修复（P2）：快照缓存供 phase4 使用——旧版在方法末尾从 store 清除
        # 快照，phase4 再从 store 重读必为 None → engine.restore_state 在
        # 恢复路径从未执行（引擎暂态机制整体死代码）。缓存后清除时序无关。
        self._resume_snapshot = snapshot
        if snapshot and self._rule_engine is not None:
            states_raw = snapshot.get("states", {})
            restored: dict[str, Any] = {}
            for eid, raw in states_raw.items():
                st = self._rule_engine.init_state(
                    raw.get("id", eid),
                    raw.get("name", eid),
                )
                st.metrics = dict(raw.get("metrics", {}))
                st.history = list(raw.get("history", []))
                st._pending_delays = list(raw.get("pending_delays", []))
                restored[eid] = st
            self._states = restored
            self._log("orchestrator",
                      f"恢复量化状态: {len(restored)} 个实体")

        # 修复（第二轮审计）：恢复时清除陈旧 error——failed 会话的旧错误
        # 若不清除，恢复运行期间前端仍显示上次的失败原因，误导用户
        self.store.update(self.session.id,
                          status=SessionStatus.SIMULATING.value,
                          phase=DeductionPhase.SIMULATION.value,
                          error="")
        self._clear_state_snapshot(self.session.id)
        self._log("orchestrator", f"续推就绪，从第 {self._resume_start_round + 1} 轮开始")

    async def _phase1_ontology(self) -> None:
        _current_phase.set("ontology")
        self._check_cancel()
        # P2: 书籍模式——本体已在书籍摄入时生成并持久化（meta.json），跳过
        if self._book_id:
            self._log("ontology", "书籍模式: 本体随书籍资产提供，跳过生成")
            self.store.update(self.session.id,
                              status=SessionStatus.GRAPH_RUNNING.value,
                              phase=DeductionPhase.GRAPH.value)
            return
        self._log("ontology", "阶段1: 本体生成开始")
        self.store.update(self.session.id,
                          status=SessionStatus.ONTOLOGY_RUNNING.value,
                          phase=DeductionPhase.ONTOLOGY.value)

        from .ontology import generate_ontology
        ontology = await generate_ontology(self.session.source_material)
        self.session.ontology = ontology

        self._log("ontology", f"本体生成完成: {len(ontology.entities)} 种实体类型, "
                  f"{len(ontology.relations)} 种关系类型")
        self.store.update(self.session.id,
                          status=SessionStatus.GRAPH_RUNNING.value,
                          phase=DeductionPhase.GRAPH.value)

    async def _phase1_5_quantify(self) -> None:
        """阶段1.5（仅量化模式）：确定规则包。叙事模式或识别失败则保持 _rule_engine=None。"""
        _current_phase.set("quantify")
        self._check_cancel()

        data = self.store.get(self.session.id)
        cfg = (data or {}).get("config_json", {}) or {}
        if isinstance(cfg, str):
            cfg = _json.loads(cfg)
        self._enable_narrate = bool(cfg.get("enable_narrate", True))
        self._enable_multi_action = bool(cfg.get("enable_multi_action", False))
        try:
            self._max_actions = int(cfg.get("max_actions", 3))
        except (TypeError, ValueError):
            self._max_actions = 3
        self._weather = str(cfg.get("weather", "") or "").strip()
        self._terrain = str(cfg.get("terrain", "") or "").strip()
        # 快速模式：强制单动作——多动作使每轮 LLM 调用增至 3 倍，轻量档舍弃
        if self._quick_mode:
            if self._enable_multi_action:
                self._log("quantify", "快速模式: 强制单动作（禁用多动作）")
            self._enable_multi_action = False
            self._max_actions = 1
        domain = (cfg.get("domain") or "narrative").strip()
        custom = cfg.get("custom_rules")
        if domain in ("", "narrative"):
            self._rule_engine = None
            return

        from .rule_engine import RuleEngine
        try:
            if domain == "custom" and custom:
                self._rule_engine = RuleEngine.from_custom(custom)
                self._log("quantify", f"阶段1.5: 使用自定义规则包（{self._rule_engine.domain}）")
            elif domain == "auto":
                self._log("quantify", "阶段1.5: 自动识别推演领域...")
                from strategy_forge.core.llm_client import DeductionLLMClient
                detected = await RuleEngine.detect_domain(
                    self.session.source_material, DeductionLLMClient())
                if detected == "narrative":
                    self._rule_engine = None
                    self._log("quantify", "未识别到明确量化领域，回退叙事模式")
                    return
                self._rule_engine = RuleEngine.from_domain(detected)
                self._log("quantify", f"识别领域: {self._rule_engine.pack.get('display_name', detected)}")
                # 修复（P1-3）：auto 检测出的领域必须回写 config，否则暂停恢复时
                # _resume_from_pause 读到的 domain 仍是 "auto" → from_domain("auto")
                # 必败 → 静默回退叙事模式 + 量化状态快照整体丢弃。
                try:
                    cfg["domain"] = detected
                    self.store.update(self.session.id,
                                      config_json=_json.dumps(cfg, ensure_ascii=False))
                except Exception as _e:
                    logger.warning("[Orchestrator] 回写检测域失败（不影响本次推演，但暂停恢复可能降级）: %s", _e)
            else:
                self._rule_engine = RuleEngine.from_domain(domain)
                self._log("quantify", f"阶段1.5: 使用领域规则包: {self._rule_engine.pack.get('display_name', domain)}")
        except Exception as e:
            logger.warning("[Orchestrator] 规则包加载失败，回退叙事: %s", e)
            self._rule_engine = None
            self._log("quantify", f"规则包加载失败，回退叙事模式: {e}")

    async def _phase2_graph(self) -> None:
        # P2: 书籍模式——图谱/向量/intel 随书籍资产提供，这里只做物化装配
        if self._book_id:
            await self._phase2_book()
            return
        _current_phase.set("graph")
        self._check_cancel()
        self._log("graph", "阶段2: GraphRAG 知识图谱构建开始")

        # 预处理: 语义分块 + 实体提取 + 向量索引
        self._log("graph", "  预处理: 语义分块 + 实体提取 + 向量索引")
        from strategy_forge.core.config import config

        from .preprocessor import DeductionPreprocessor

        preprocessor = DeductionPreprocessor(
            workspace_root=config.project_root,
            session_id=self.session.id,
        )
        preprocessor.set_progress_callback(
            lambda cur, tot: self._log("preprocess",
                                       f"LLM 实体发现进度 {cur}/{tot}")
        )
        # 修复（第二轮审计）：接收 preprocess 返回值——实体别名表随之传给
        # build_graph，实体消解时把别名合并回标准名（旧版预处理发现了别名
        # 但图谱侧无从得知 → 同一实体因别名分裂为两个节点）。
        presult = await preprocessor.preprocess(self.session.source_material)
        # P3-4②: 向量索引降级（维度探测失败/批量嵌入失败）→ 会话日志显式
        # 标记"无原文召回"（旧版静默带残缺跑完全程，用户无感知）。
        if getattr(presult, "index_degraded", ""):
            self._log("preprocess",
                      f"⚠️ 向量索引不可用: {presult.index_degraded}"
                      f"——本次推演无原文召回")
        self._preprocessor = preprocessor

        from .graph_builder import build_graph
        gstats = await build_graph(
            source=self.session.source_material,
            graph=self.graph,
            ontology=self.session.ontology,
            log_fn=self._log,
            preprocessor=preprocessor,
            entity_aliases=getattr(presult, "entity_aliases", None) or None,
        ) or {}

        e_count = self.graph.count_entities()
        r_count = self.graph.count_relations()
        self.session.entity_count = e_count
        self.session.relation_count = r_count

        self._log("graph", f"图谱构建完成: {e_count} 实体, {r_count} 关系")

        # ── 产出预检（快速失败）：材料 substantial 而抽取过浅 → 立即报错并给出
        # 准确诊断。旧版无此守卫：主内容块 LLM 抽取失败被静默跳过后，管线带着
        # 残缺图谱（几个实体）继续走阶段3，几分钟后才报误导性的「0 个智能体，
        # 请检查 LLM 服务状态」——而阶段1 本体构建已成功，连接根本正常，真正
        # 问题是抽取过浅/无核心博弈者。快速失败既省时又给对诊断方向。
        _src_len = len(self.session.source_material or "")
        if _src_len > 2000 and e_count <= 3:
            _failed = gstats.get("failed", 0)
            _chunks = gstats.get("chunks", 0)
            _hint = f"（{_chunks} 个语义块中 {_failed} 块抽取失败）" if _chunks else ""
            raise RuntimeError(
                f"阶段2实体抽取异常稀疏：{_src_len} 字材料仅抽出 {e_count} 个实体{_hint}。"
                f"该信息密度的材料通常包含远多于 {e_count} 个博弈实体，"
                f"疑似 LLM 输出被截断、响应超时或返回格式异常"
                f"（阶段1 本体构建已成功，说明 LLM 连接本身正常）。"
                f"请检查模型响应速度/上下文长度/超时配置后重试。")

        if e_count == 0:
            self._log("graph", "⚠️ 图谱未提取到任何实体——种子材料可能过短或格式无法解析")
        self.store.update(self.session.id, entity_count=e_count, relation_count=r_count,
                           status=SessionStatus.AGENTS_RUNNING.value,
                           phase=DeductionPhase.AGENTS.value)

        # ── 实体质量预检：高频实体类型合理性 + 行动证据覆盖率 ──
        _precheck_entity_quality(self.graph, preprocessor, self._log)

        # Phase 2.5: Intelligence sorting — classify entities before agent creation
        self._intel_list: list[dict] = []
        # 叙事模式保留全量实体，跳过 IntelSorter 过滤
        if self._rule_engine is not None:
            try:
                from strategy_forge.core.llm_client import DeductionLLMClient as LLMClient
                from strategy_forge.engine.intel_sorter import sort_entities
                entity_names = list(self.graph.get_entity_names())
                domain = self._rule_engine.domain
                from strategy_forge.core.rule_templates import get_domain_prompt
                dr = get_domain_prompt(domain, "intel_extra_rules")
                if dr:
                    self._log("graph", f"领域 {domain} 自定义筛选规则已启用（{len(dr)} chars）")
                self._intel_list = await sort_entities(
                    self.session.source_material, entity_names, LLMClient(),
                    domain=domain)
                if self._intel_list:
                    self._log("graph", f"情报整理: {len(self._intel_list)} 实体的别名和层级关系已提取")
                    self._merge_sorter_aliases()
            except Exception as e:
                logger.warning("[Orchestrator] 情报整理失败，使用全部实体: %s", e)
                self._intel_list = []
        else:
            # 叙事模式：用 NarrativeSorter (LLM) 做故事角色分类
            self._log("graph", "叙事模式：故事编辑分类实体...")
            try:
                from strategy_forge.core.llm_client import DeductionLLMClient as LLMClient
                from strategy_forge.engine.narrative_sorter import sort_narrative_entities
                entity_names = list(self.graph.get_entity_names())
                # 查询每个实体的图类型（Person/Location/Organization/Position 等），
                # 传入 sorter 供 LLM 判断角色 vs 背景（地点/机构/职衔应排除）
                entity_types: dict[str, str] = {}
                try:
                    # P2 修复：改用公开 query() API（含连接守卫），不再穿透
                    # graph._conn——直连绕过 _check_conn 且返回迭代器对象，
                    # 与 query() 的行列表契约不一致
                    rows = self.graph.query(
                        f"MATCH (e:{self.graph.NODE_TABLE}) RETURN e.name, e.type")
                    for r in rows:
                        if r[0] and r[1]:
                            entity_types[str(r[0])] = str(r[1])
                except Exception:
                    logger.warning("[Orchestrator] 叙事模式实体类型查询失败")
                    pass
                # 传递预处理器的实体统计和分块数据，供超长文本构建全局视图
                pp = getattr(self, "_preprocessor", None)
                pp_result = pp.result if pp else None
                entity_freq = getattr(pp_result, "entity_frequencies", None) if pp_result else None
                entity_cov = getattr(pp_result, "entity_chunk_coverage", None) if pp_result else None
                chunk_texts = [c.content for c in pp_result.chunks] if pp_result and pp_result.chunks else None
                self._intel_list = await sort_narrative_entities(
                    self.session.source_material, entity_names, LLMClient(),
                    entity_frequencies=entity_freq,
                    entity_chunk_coverage=entity_cov,
                    chunk_texts=chunk_texts,
                    entity_types=entity_types,
                )
                if self._intel_list:
                    self._log("graph", f"故事编辑: {len(self._intel_list)} 实体的别名和层级关系已提取")
                    self._merge_sorter_aliases()
            except Exception as e:
                logger.warning("[Orchestrator] 叙事模式分类失败: %s", e)
                self._intel_list = []

    async def _phase2_book(self) -> None:
        """书籍模式阶段2：物化书籍资产（跳过预处理/抽取/情报分类）。

        图谱（Kuzu + 溯源 sidecar）已由 engine.start 在开库前复制到会话
        目录；这里装配检索层：
          1. 挂载书籍 chunk 表（book_chunks_<bid>，跨会话共享只读）+
             初始化会话私有事件表；
          2. 从 meta.json 重建 PreprocessResult（章节索引/别名/频次——
             注册中心与报告器依赖）；
          3. 加载摄入时计算的故事角色分类（intel.json）。
        """
        _current_phase.set("graph")
        self._check_cancel()
        self._log("graph", f"书籍模式: 物化书籍资产 (book_id={self._book_id})")

        from strategy_forge.core.config import config

        from .book_ingest import load_book_meta
        from .preprocessor import DeductionPreprocessor, PreprocessResult

        book_dir = config.deduction_data_dir / "books" / self._book_id
        meta = load_book_meta(book_dir) or {}

        preprocessor = DeductionPreprocessor(
            workspace_root=config.project_root,
            session_id=self.session.id,
        )
        table_name = meta.get("chunk_table") or f"book_chunks_{self._book_id}"
        if not preprocessor.attach_chunk_table(table_name):
            self._log("graph",
                      f"⚠️ 书籍 chunk 表不可用（{table_name}），原文召回降级")
        # 重建预处理结果（注册中心别名词典/报告器章节索引依赖）
        aliases = {k: set(v or [])
                   for k, v in (meta.get("entity_aliases") or {}).items()}
        preprocessor.set_result(PreprocessResult(
            session_id=self.session.id,
            chunks=[],
            high_freq_entities={},
            low_freq_entities={},
            entity_aliases=aliases,
            total_chunks=int(meta.get("total_chunks") or 0),
            total_entities=len(aliases),
            entity_frequencies=dict(meta.get("entity_frequencies") or {}),
            entity_chunk_coverage=dict(meta.get("entity_chunk_coverage") or {}),
            chapters=list(meta.get("chapters") or []),
        ))
        self._preprocessor = preprocessor

        # 故事角色分类（书籍摄入时计算，全会话共享；缺失降级为空）
        self._intel_list: list[dict] = []
        intel_path = book_dir / "intel.json"
        if intel_path.exists():
            try:
                self._intel_list = (
                    _json.loads(intel_path.read_text(encoding="utf-8")).get("intel")
                    or [])
            except Exception as e:
                logger.warning("[Orchestrator] 书籍 intel 读取失败（降级）: %s", e)
        if self._intel_list:
            self._log("graph", f"书籍情报: 载入 {len(self._intel_list)} 条角色分类")

        e_count = self.graph.count_entities()
        r_count = self.graph.count_relations()
        self.session.entity_count = e_count
        self.session.relation_count = r_count
        self._log("graph",
                  f"书籍图谱物化完成: {e_count} 实体, {r_count} 关系, "
                  f"{len(meta.get('chapters') or [])} 章节")
        self.store.update(self.session.id, entity_count=e_count,
                          relation_count=r_count,
                          status=SessionStatus.AGENTS_RUNNING.value,
                          phase=DeductionPhase.AGENTS.value)

    def _merge_sorter_aliases(self) -> None:
        merged_total = 0
        for e in self._intel_list:
            aliases = e.get("aliases") or []
            if aliases:
                try:
                    merged_total += self.graph.merge_alias_nodes(e.get("name", ""), aliases)
                except Exception as ex:
                    logger.debug("[Orchestrator] 别名合并失败 %s: %s", e.get("name"), ex)
        if merged_total:
            e_count2 = self.graph.count_entities()
            self.store.update(self.session.id, entity_count=e_count2)
            self._log("graph", f"别名合并: 并入 {merged_total} 个别名节点，实体数→{e_count2}")
            # 刷新 intel_list：合并后某些名称可能消失，用图中实际存在的名称替换
            graph_names = set(self.graph.get_entity_names())
            for e in self._intel_list:
                if e.get("name", "") in graph_names:
                    continue
                for alias in e.get("aliases", []):
                    if alias in graph_names:
                        old = e["name"]
                        e["name"] = alias
                        aliases = e.get("aliases", [])
                        if isinstance(aliases, list):
                            aliases = [a for a in aliases if a != alias] + [old]
                        e["aliases"] = aliases
                        break

    async def _phase3_agents(self) -> None:
        _current_phase.set("agents")
        self._check_cancel()
        self._log("agents", "阶段3: 智能体工厂开始")

        from .agent_factory import create_agents_from_graph
        from .entity_registry import build_registry
        cfg_data = self.store.get(self.session.id)
        cfg: dict = {}
        pre_goals: list[str] = []
        if cfg_data:
            cfg = cfg_data.get("config_json", {}) or {}
            if isinstance(cfg, str):
                cfg = _json.loads(cfg)
            pre_goals = cfg.get("pre_goals", [])

        # 构建实体注册中心（唯一权威数据源）
        entity_registry = await build_registry(
            graph=self.graph,
            preprocessor=getattr(self, "_preprocessor", None),
            intel_list=getattr(self, "_intel_list", None) or None,
            source_material=self.session.source_material,
            domain=getattr(self._rule_engine, "domain", "") if self._rule_engine else "",
            log_fn=self._log,
        )
        # 修复（第二轮审计）：注册中心引用存 self——phase5 报告需要它的
        # 频次/保留理由（谁是核心博弈者）注入智能体概览，旧版只在局部变量，
        # reporter 的注册中心分支恒不可达。
        self._entity_registry = entity_registry
        self._log("agents", f"注册中心: {entity_registry.kept}/{entity_registry.total} 实体保留为博弈者")
        self._log("agents", f"  排除明细: {' | '.join(f'{k}:{v}' for k,v in sorted(entity_registry.discard_reasons.items()))}")

        agents = await create_agents_from_graph(
            graph=self.graph,
            source_material=self.session.source_material,
            log_fn=self._log,
            preprocessor=getattr(self, "_preprocessor", None),
            pre_interventions=pre_goals if pre_goals else None,
            intel_list=getattr(self, "_intel_list", None) or None,
            domain=getattr(self._rule_engine, "domain", "") if self._rule_engine else "",
            entity_registry=entity_registry,
            max_tier1=_QUICK_MAX_AGENTS if self._quick_mode else None,
        )
        # 修复（第二轮审计 P1-1）：零智能体守卫——与恢复路径（_resume_from_pause）
        # 同语义。LLM 部分故障时注册中心可能全部 DISCARD → persons 空 →
        # agents 空；旧版直接 agent_count=0 进 Phase 4，产出零动作空报告且
        # 状态标 complete，用户无从得知根因。现立即失败并给出根因提示。
        # 修复（本次）：报错按根因分流——「无 tier1 核心博弈者」（抽取过浅/分级
        # 过严）与「候选实体人设生成全部失败」（LLM 连接/解析故障）是两回事，
        # 旧版笼统报「请检查 LLM 服务状态」会误导排查方向。
        if not agents:
            t1n = len(entity_registry.get_tier1())
            t2n = len(entity_registry.get_tier2())
            detail = (f"注册中心保留 {entity_registry.kept}/{entity_registry.total} 实体"
                      f"（一级核心博弈者={t1n}，二级次级={t2n}）。")
            if t1n == 0:
                _t2names = "、".join(e.name for e in entity_registry.get_tier2()[:5])
                detail += (f"无一级核心博弈者可生成智能体——保留实体均为二级/三级参与者"
                           f"（{_t2names or '无'} 等）。这通常源于阶段2 实体抽取过浅"
                           f"（核心博弈方未被识别）或 L2 分级过严，"
                           f"请检查种子材料信息密度与实体抽取质量。")
            else:
                detail += (f"有 {t1n} 个一级核心博弈者，但其人设生成全部失败，"
                           f"请检查 LLM 连接或模型配置。")
            raise RuntimeError(f"智能体生成失败：0 个智能体。{detail}")
        self.session.agent_count = len(agents)
        self._agents = agents
        self._pre_goals = pre_goals

        # 将预目标写入向量库动态事件表 (immutable_goal, priority=0.9)
        # 确保长期推演中智能体"不忘初心"
        pp = getattr(self, "_preprocessor", None)
        if pp and pre_goals:
            for goal in pre_goals:
                try:
                    pp.add_event_memory(
                        content=goal, agent_id="system_user",
                        round_number=1, event_type="immutable_goal",
                        priority=0.9,
                    )
                except Exception:
                    logger.warning("[Orchestrator] 不可变目标注入向量库失败")
                    pass
            self._log("agents", f"已注入 {len(pre_goals)} 个不可变目标到向量库")

        self._log("agents", f"智能体工厂完成: {len(agents)} 个智能体生成")
        self.store.update(self.session.id, agent_count=len(agents),
                          status=SessionStatus.SIMULATING.value,
                          phase=DeductionPhase.SIMULATION.value)

    def _resolve_total_rounds(self) -> int:
        """自适应轮数：会话无显式 total_rounds 时按性质决定上限。

        轮数设定已从前端移除（降级为安全上限+收敛早停）：
        - 显式指定（旧版前端/API/集成直传 config，创建时已钳 [1,100]）优先；
        - 快速模式封顶 5 轮（run() 封顶逻辑已持久化，此处兜底）；
        - 有 pre-goal → _ADAPTIVE_MAX_ROUNDS：收敛检查判定核心问题已有明确
          答案即提前收束，实际轮数由收敛决定；
        - 无 pre-goal → _ADAPTIVE_NOGOAL_MAX：无收敛信号，兜底预算。
        解析值回写会话行与 config（与快速模式轮次封顶同模式），resume/重新
        推演路径读取确定值——回写的是自适应上限而非实际末轮，重新推演仍
        获得完整上限（实际末轮只影响展示，由前端按状态区分）。
        """
        cfg_data = self.store.get(self.session.id) or {}
        cfg = cfg_data.get("config_json", {}) or {}
        if isinstance(cfg, str):
            try:
                cfg = _json.loads(cfg)
            except Exception:
                cfg = {}
        explicit: int | None = None
        if isinstance(cfg, dict) and cfg.get("total_rounds") is not None:
            try:
                explicit = int(cfg["total_rounds"])
            except (TypeError, ValueError):
                explicit = None
        if explicit is not None:
            resolved = max(1, min(explicit, _ADAPTIVE_MAX_ROUNDS))
        elif self._quick_mode:
            resolved = _QUICK_MAX_ROUNDS
        elif getattr(self, "_pre_goals", None):
            resolved = _ADAPTIVE_MAX_ROUNDS
        else:
            resolved = _ADAPTIVE_NOGOAL_MAX
        if resolved != int(getattr(self.session, "total_rounds", 0) or 0):
            self.session.total_rounds = resolved
            try:
                if isinstance(cfg, dict):
                    cfg["total_rounds"] = resolved
                    self.store.update(self.session.id, total_rounds=resolved,
                                      config_json=_json.dumps(cfg, ensure_ascii=False))
                else:
                    self.store.update(self.session.id, total_rounds=resolved)
            except Exception as _e:
                logger.warning("[Orchestrator] 自适应轮数持久化失败（仅内存值生效）: %s", _e)
        _src = ("显式指定" if explicit is not None
                else "快速模式封顶" if self._quick_mode
                else "有目标·自适应上限" if getattr(self, "_pre_goals", None)
                else "无目标·兜底上限")
        self._log("simulation", f"自适应轮数: {resolved} 轮[{_src}]（收敛即提前停止）")
        return resolved

    async def _phase4_simulation(self) -> None:
        _current_phase.set("simulation")
        self._check_cancel()
        total_rounds = self._resolve_total_rounds()
        re_engine = self._rule_engine
        states: dict[str, Any] = self._states
        if re_engine is not None and not states:
            # Seed data extraction (always on for quantified mode, snapshot-reuse on resume)
            seed_metrics: dict[str, dict[str, float]] = {}
            cfg_data = self.store.get(self.session.id) or {}
            cfg = (cfg_data.get("config_json", {}) or {})
            if isinstance(cfg, str):
                cfg = _json.loads(cfg)
            seed_metrics = cfg.get("seed_metrics", {})
            if seed_metrics:
                self._log("simulation", f"种子数据从快照恢复: {len(seed_metrics)} 个实体")
            else:
                try:
                    from strategy_forge.core.llm_client import DeductionLLMClient as LLMClient
                    from strategy_forge.engine.seed_extractor import extract_seed_metrics
                    seed_metrics = await extract_seed_metrics(
                        self.session.source_material, re_engine.metrics(), LLMClient(),
                        entity_names=[a.name for a in self._agents])
                    if seed_metrics:
                        detail = ", ".join(f"{n}({len(m)}指标)" for n, m in seed_metrics.items())
                        self._log("simulation", f"种子数据提取: {len(seed_metrics)} 个实体 — {detail}")
                        cfg["seed_metrics"] = seed_metrics
                        self.store.update(self.session.id,
                                          config_json=_json.dumps(cfg, ensure_ascii=False))
                except Exception as e:
                    self._log("simulation", f"种子数据提取失败，使用规则包默认值: {e}")

            # 种子指标模糊匹配（精确→归一化→唯一包含），并对未命中实体告警
            matched_seed, unmatched_seeds, missing_agents = match_seed_metrics(
                seed_metrics, [a.name for a in self._agents])
            if unmatched_seeds:
                self._log("simulation",
                          f"⚠ 种子数据中 {len(unmatched_seeds)} 个实体未匹配到智能体（使用规则包默认值）: "
                          + ", ".join(unmatched_seeds[:10]))
            if missing_agents and seed_metrics:
                self._log("simulation",
                          f"⚠ {len(missing_agents)}/{len(self._agents)} 个智能体无种子数据（使用规则包默认值）: "
                          + ", ".join(missing_agents[:10]))

            for a in self._agents:
                init = dict(re_engine.pack["initial_metrics"])
                overrides = matched_seed.get(a.name, {})
                for m, v in overrides.items():
                    if m in init:
                        with contextlib.suppress(TypeError, ValueError):
                            init[m] = max(0.0, min(100.0, float(v)))
                states[a.entity_id] = EntityState(
                    id=a.entity_id, name=a.name, domain=re_engine.domain,
                    metrics=init, history=[])
            self._states = states
            self._log("simulation",
                      f"阶段4: 量化并行模拟开始 ({total_rounds} 轮, {len(states)} 个量化实体, "
                      f"领域={re_engine.domain})")
        elif re_engine is not None:
            # 暂停恢复：self._states 已从快照还原，跳过 initial_metrics 重建——
            # 旧版无条件重建会把全部实体指标回退到初值（已推演轮数作废）。
            self._log("simulation",
                      f"阶段4: 量化并行模拟恢复 ({total_rounds} 轮, {len(states)} 个量化实体, "
                      f"领域={re_engine.domain})")
        else:
            self._log("simulation", f"阶段4: 并行模拟开始 ({total_rounds} 轮)")

        from .simulator import SimulationEngine

        # 构建算法模块链（ODE + Physics）
        algorithm_modules = []
        if re_engine is not None:
            from strategy_forge.algorithms.module_utils import build_module_chain
            algorithm_modules = build_module_chain(re_engine)
            self._log("simulation",
                      f"算法模块加载: {', '.join(m.name for m in algorithm_modules)}")

        # 模拟决策温度：接入配置（设置界面/FORGE_LLM_TEMPERATURE 真实生效），钳制到 [0,1.5]
        from strategy_forge.core.providers import registry as _reg
        try:
            _sim_temp = max(0.0, min(1.5, float(_reg.llm_temperature)))
        except Exception:
            _sim_temp = 0.6

        engine = SimulationEngine(
            agents=self._agents,
            graph=self.graph,
            total_rounds=total_rounds,
            log_fn=self._log,
            preprocessor=getattr(self, "_preprocessor", None),
            pre_goals=getattr(self, "_pre_goals", []),
            rule_engine=re_engine,
            states=states if re_engine is not None else None,
            enable_narrate=self._enable_narrate,
            enable_multi_action=self._enable_multi_action,
            max_actions=self._max_actions,
            env={"weather": self._weather, "terrain": self._terrain} if (self._weather or self._terrain) else None,
            cancel_event=self._cancel,
            max_concurrent=getattr(self, "_max_concurrent", None),
            temperature=_sim_temp,
            # 稳定种子：Python 内置 hash() 带进程级盐值，跨重启不可复现；
            # 改用 crc32 保证同一 session 的推演（含空间散布）完全可复现
            seed=zlib.crc32(self.session.id.encode("utf-8")) % (2**31),
            algorithm_modules=algorithm_modules,
            fsm_override_store=self._fsm_override_store,
        )
        self._engine = engine

        # 恢复暂停前的引擎暂态（如果有）
        # 修复（P2 死代码）：旧版从 store 重读快照，但 _resume_from_pause 末尾
        # 已把快照从 store 清除 → 恢复路径上本块恒为 None，engine.restore_state
        # 从未执行（事件历史/情报队列/人格日志/FSM/空间等暂态全部静默丢失）。
        # 现优先使用 _resume_from_pause 缓存的快照，store 重读仅作兜底。
        snapshot = getattr(self, "_resume_snapshot", None)
        if snapshot is None:
            data = self.store.get(self.session.id)
            if data:
                cfg = (data or {}).get("config_json", {}) or {}
                if isinstance(cfg, str):
                    cfg = _json.loads(cfg)
                snapshot = self._load_state_snapshot(cfg)
        if snapshot and snapshot.get("engine"):
            engine.restore_state(snapshot["engine"])
            self._log("orchestrator", "从快照恢复引擎暂态（事件历史/情报队列/人格日志/FSM/空间状态等）")

        # 修复（P2）：恢复暂停前已完成轮次——旧版快照不存 rounds，恢复后
        # 报告只见 resume 后轮次（暂停前的推演内容/事件/状态演化全部丢失）
        rounds: list[SimulationRound] = []
        if snapshot and snapshot.get("rounds"):
            rounds = _rounds_from_json(snapshot["rounds"])
            if rounds:
                self._log("orchestrator",
                          f"从快照恢复 {len(rounds)} 个已完成轮次（暂停前推演内容）")
        # 修复（P2）：立即别名到 self._simulation_rounds——旧版只在循环结束后
        # 赋值，中途暂停时快照拿不到任何已完成轮次。同一 list 对象逐轮追加，
        # 快照任意时刻都反映最新进度。
        self._simulation_rounds = rounds
        start_rnd = self._resume_start_round + 1
        pre_goals = getattr(self, "_pre_goals", []) or []
        # 设定轮数是上限而非必跑条件：自第 _FIRST_CONV_CHECK_ROUND 轮起每轮
        # 判定目标是否已显现，已显现则提前收束，不再跑满剩余轮数
        # （不空转到下一检查点）
        for rnd in range(start_rnd, total_rounds + 1):
            if self._cancel is not None and self._cancel.is_set():
                self._log("simulation", "推演收到取消信号，提前终止")
                raise _PhaseCancelledError()
            _current_round.set(rnd)
            self._log("simulation", f"  第 {rnd}/{total_rounds} 轮开始")
            result = await engine.run_round(rnd)
            rounds.append(result)
            self.session.current_round = rnd
            self.store.update(self.session.id, current_round=rnd)
            self._log("simulation", f"  第 {rnd} 轮完成: {len(result.actions)} 个动作")
            # 修复（第二轮审计）：全灭提前终止——旧版全部实体淘汰后仍空转
            # 剩余轮次（run_round 返回空轮），且收敛检查继续对死状态发起
            # LLM 调用（浪费 token 且可能产出无意义裁决）。
            if re_engine is not None and states and \
                    not any(re_engine.is_alive(st) for st in states.values()):
                self._log("simulation", f"全部实体已淘汰（第 {rnd} 轮），推演提前终止")
                break
            if self._round_callback:
                snapshot = result.state_delta.get("snapshot") if hasattr(result, "state_delta") else None
                self._round_callback(rnd, total_rounds, snapshot)
            # Persist token stats incrementally (survives pause/interrupt)
            from strategy_forge.core.token_counter import accumulator, merge_persisted_stats
            stats = accumulator.get_session_stats(self.session.id)
            if stats:
                # P3-2 修复：与 DB 存量逐 key max 合并——后端重启后累加器
                # 为空，resume 后首轮写入否则会以"仅 resume 后"的统计覆写
                # 暂停前累计值（token 计量系统性少计）
                _old = (self.store.get(self.session.id) or {}).get("token_json")
                self.store.update(self.session.id,
                                  token_json=_json.dumps(
                                      merge_persisted_stats(_old, stats),
                                      ensure_ascii=False))
            # ── 目标收敛检查：自第 _FIRST_CONV_CHECK_ROUND 轮起每轮判定
            # 核心问题是否已可明确回答（每轮判定——判定即收敛立即收束）──
            if pre_goals and rnd < total_rounds and rnd >= _FIRST_CONV_CHECK_ROUND:
                self._goal_check_count = getattr(self, "_goal_check_count", 0) + 1
                resolved, verdict = await self._check_goal_convergence(rounds, rnd)
                if resolved:
                    # 确认闸门：单次利好判定可能是裁判噪声，连续两次一致才收束
                    # （防一次性假阳性早收导致报告单薄，见 _CONV_CONFIRM_STREAK）。
                    # getattr 兜底：object.__new__ 构造的最小实例可能未跑 __init__。
                    self._goal_resolved_streak = getattr(self, "_goal_resolved_streak", 0) + 1
                    if self._goal_resolved_streak >= _CONV_CONFIRM_STREAK:
                        self._goal_resolution = verdict
                        self._goal_converged = True
                        self._goal_converged_round = rnd
                        self._log("simulation",
                                  f"目标收敛检查(第{rnd}轮): 核心问题已有明确答案"
                                  f"（连续{self._goal_resolved_streak}次确认），提前收束 — {verdict}")
                        break
                    self._log("simulation",
                              f"目标收敛检查(第{rnd}轮): 出现收敛信号"
                              f"（{self._goal_resolved_streak}/{_CONV_CONFIRM_STREAK}次确认），"
                              f"下一轮复核 — {verdict}")
                else:
                    self._goal_resolved_streak = 0
                    self._goal_last_gap = verdict or ""
                if verdict and not resolved:
                    self._log("simulation", f"目标收敛检查(第{rnd}轮): 尚未收敛 — {verdict}")
                    # 导演反馈闭环：把"缺失的决定性事件"注入后续轮次，
                    # 推动局势向可判定演进（只提示缺什么，不指定谁该赢）。
                    # 描述性目标不强求"摊牌"——改为催促产出可支撑判断的
                    # 实质性事件（竞争性判据对预测型问题错位，实测 9 次
                    # 收敛检查全未收敛且反馈反复催促摊牌）。
                    # 节流：每轮判定下每次失败都注入会刷屏事件记忆——仅每
                    # _DIRECTOR_FEEDBACK_EVERY 轮注入一次（last_gap 仍每轮更新）。
                    pp = getattr(self, "_preprocessor", None)
                    if pp is not None and rnd % _DIRECTOR_FEEDBACK_EVERY == 0:
                        try:
                            goals_text = "；".join(pre_goals)
                            if _is_descriptive_goal(pre_goals):
                                _hint = (f"【导演提示·第{rnd}轮】核心问题（{goals_text}）尚无法明确判定，"
                                         f"当前缺失的判断依据：{verdict}。后续行动应产生足以支撑对该问题"
                                         f"作出明确判断的实质性事件——立场与方式由你根据自身利益决定，"
                                         f"不要原地观望或重复既有行为。")
                            else:
                                _hint = (f"【导演提示·第{rnd}轮】核心问题（{goals_text}）尚无法判定，"
                                         f"缺失的决定性进展：{verdict}。后续行动应实质性推动此类摊牌"
                                         f"事件发生——立场与方式由你根据自身利益决定，不要原地观望"
                                         f"或重复既有行为。")
                            pp.add_event_memory(
                                content=_hint,
                                agent_id="director", round_number=rnd,
                                event_type="user_intervention", priority=0.95,
                            )
                            self._log("simulation", f"导演反馈已注入(第{rnd}轮): 推动缺失进展 — {verdict[:60]}")
                        except Exception as e:
                            logger.debug("[Orchestrator] 导演反馈注入失败(忽略): %s", e)
            # ── 终局倒计时压力（收敛强化 L2）：最后 _COUNTDOWN_WINDOW 轮窗口
            # 起点注入期限指令（读秒效应）——agents 不知道截止日临近而持续
            # 漂移/观望，期限指令推动决定性行动/立场定局，降低"到上限仍未
            # 收敛"概率。仅窗口起点注入一次，避免事件记忆刷屏。
            if (pre_goals and total_rounds > _COUNTDOWN_WINDOW
                    and total_rounds - rnd == _COUNTDOWN_WINDOW):
                pp = getattr(self, "_preprocessor", None)
                if pp is not None:
                    try:
                        _cd_goals = "；".join(pre_goals)
                        pp.add_event_memory(
                            content=(f"【终局倒计时·第{rnd}轮】推演将在 {_COUNTDOWN_WINDOW} 轮后到达"
                                     f"轮数上限。核心问题（{_cd_goals}）尚缺决定性判定——各方必须在"
                                     f"此窗口内做出决定性行动或明确立场，原地观望或重复既有行为将"
                                     f"导致核心问题无法定局裁决，报告只能保留'方向性判断'。"),
                            agent_id="director", round_number=rnd,
                            event_type="user_intervention", priority=0.97,
                        )
                        self._log("simulation",
                                  f"终局倒计时已注入(第{rnd}轮): 距上限 {_COUNTDOWN_WINDOW} 轮")
                    except Exception as e:
                        logger.debug("[Orchestrator] 终局倒计时注入失败(忽略): %s", e)

        # 修复（第二轮审计）：实际末轮强制冲刷待决延迟——收敛 break / 全灭
        # break 时实际末轮 < total_rounds，simulator 内部的末轮冲刷守卫
        # （round >= total_rounds）恒假 → "N 轮后结算"的延迟效应静默丢失，
        # 终局裁决与叙事可能矛盾。正常跑满时 simulator 已冲刷，此处为无害
        # no-op（flush_delays 空队列返回空）。
        if rounds:
            try:
                engine.flush_pending_delays_final(rounds[-1].round_number)
            except Exception as e:
                logger.warning("[Orchestrator] 末轮延迟冲刷失败（忽略）: %s", e)

        # ── 上限兜底方向性裁决（收敛强化 L3）：跑满上限仍未收敛时，追加一次
        # 最宽判据裁决，给出"最可辩护的方向性判断+置信度+缺失条件"，避免报告
        # 只有"未收敛+缺口"而核心问题始终没有答案。仅对极少数漏到上限的会话
        # 触发这一次调用（L1 判据阶梯放宽 + L2 倒计时压力后已罕见）；LLM 失败
        # 回退原未收敛呈现，绝不阻塞报告。
        if pre_goals and rounds and not self._goal_converged:
            try:
                _bv, _conf = await self._final_best_effort_verdict(rounds)
                if _bv:
                    self._goal_resolution = _bv
                    self._best_effort = True
                    self._best_effort_confidence = _conf
                    self._log("simulation",
                              f"上限兜底方向性裁决已生成(置信度: {_conf or '未知'}) — {_bv[:60]}")
            except Exception as e:
                logger.warning("[Orchestrator] 上限兜底裁决生成失败（忽略）: %s", e)

        self._simulation_rounds = rounds
        self._personality_log = list(getattr(engine, "_personality_log", []) or [])
        self._log("simulation", f"模拟完成: {len(rounds)} 轮, "
                  f"{sum(len(r.actions) for r in rounds)} 个总动作")
        self.store.update(self.session.id,
                          status=SessionStatus.REPORTING.value,
                          phase=DeductionPhase.REPORT.value)

    async def _check_goal_convergence(self, rounds: list[SimulationRound],
                                      round_no: int = 0) -> tuple[bool, str]:
        """用 LLM 判定推演核心问题是否已可基于事件给出明确答案。

        返回 (resolved, verdict)。resolved=True 时 verdict 为答案+依据；
        False 时 verdict 为缺失的决定性条件（可为空）。判定失败一律视为未收敛。
        round_no 为当前轮次号（L1 判据定档依据）；为 0 时退回累计检查次数。
        """
        from strategy_forge.core.llm_client import DeductionLLMClient as LLMClient
        from strategy_forge.core.llm_client import Message

        from ._utils import extract_json, extract_text

        name_map = {a.entity_id: a.name for a in getattr(self, "_agents", [])}
        events: list[str] = []
        for r in rounds[-12:]:
            for act in r.actions:
                who = name_map.get(act.agent_id, act.agent_id[:8])
                events.append(f"[轮{r.round_number}] {who}: {act.content[:60]}")
        if not events:
            return False, ""

        goals_text = "；".join(getattr(self, "_pre_goals", []))
        # 判据阶梯放宽（收敛强化 L1）：按已运行轮数定档（每轮判定下轮数口径
        # 比检查次数口径稳定——检查次数跨 resume 清零重计），避免恒定严格
        # 判据"烧满上限仍无结论"（描述性/竞争型分流与放宽阶梯见
        # _convergence_criteria）
        criterion, example, tier_note = _convergence_criteria(
            getattr(self, "_pre_goals", []),
            int(round_no) if round_no else
            int(getattr(self, "_goal_check_count", 0) or 0))
        prompt = (
            "你是推演裁判。基于近期事件，判断推演核心问题是否已经可以给出明确、可辩护的答案。\n"
            + criterion + "\n"
            + (f"说明：{tier_note}。\n" if tier_note else "")
            + "\n## 示例\n"
            + example +
            '未收敛：{"resolved": false, "verdict": "各方仍在试探性外交，尚未出现决定性军事行动或实质性联盟破裂"}\n\n'
            f"## 核心问题\n{goals_text}\n\n"
            "## 近期事件\n" + "\n".join(events[-40:]) + "\n\n"
            '## 输出 JSON（纯 JSON）\n'
            '{"resolved": true或false, "verdict": "若已收敛：明确答案+关键依据(150字内，'
            '务必完整成句，禁止写半句)；若未收敛：还缺什么决定性事件(40字内)"}'
        )
        try:
            client = LLMClient()
            resp = await client.chat_json(
                [Message(role="user", content=prompt)],
                system="你是推演收敛判定裁判，只输出 JSON。",
                # max_tokens/切片放宽：旧值 300/[:200] 使多点格局判词被砍成
                # 半句（"…停火路线图进入"截断实例）——判词是报告结论的门面，
                # 宁可多花 token 不可断句。
                schema_name="convergence", temperature=0.2, max_tokens=600)
            data = extract_json(extract_text(resp))
            if isinstance(data, dict):
                return bool(data.get("resolved")), str(data.get("verdict", ""))[:400]
        except Exception as e:
            logger.debug("[Orchestrator] 目标收敛判定失败(忽略): %s", e)
        return False, ""

    async def _final_best_effort_verdict(self, rounds: list[SimulationRound]) -> tuple[str, str]:
        """上限兜底裁决（收敛强化 L3）：未完全收敛也给出最可辩护的方向性判断。

        与 _check_goal_convergence 不同：不要求"已收敛"才输出答案——裁判被
        明确要求即使局势未定局也必须给出最可能的走向、各方相对强弱与仍缺的
        决定性条件（best-effort 语义）。返回 (verdict, confidence)；判定失败
        返回 ("", "")——调用方回退原未收敛呈现，绝不阻塞报告。
        """
        from strategy_forge.core.llm_client import DeductionLLMClient as LLMClient
        from strategy_forge.core.llm_client import Message

        from ._utils import extract_json, extract_text

        name_map = {a.entity_id: a.name for a in getattr(self, "_agents", [])}
        events: list[str] = []
        for r in rounds[-12:]:
            for act in r.actions:
                who = name_map.get(act.agent_id, act.agent_id[:8])
                events.append(f"[轮{r.round_number}] {who}: {act.content[:60]}")
        if not events:
            return "", ""
        goals_text = "；".join(getattr(self, "_pre_goals", []))
        prompt = (
            "你是推演总裁判。推演已到达轮数上限，核心问题尚未获得完全收敛的决定性判定。\n"
            "基于全部事件，给出最可辩护的方向性判断：即使局势未完全定局，也必须给出"
            "最可能的结局走向、各方的相对强弱，以及仍缺失的决定性条件。\n\n"
            f"## 核心问题\n{goals_text}\n\n"
            "## 近期事件\n" + "\n".join(events[-40:]) + "\n\n"
            "## 输出 JSON（纯 JSON）\n"
            '{"verdict": "方向性判断+关键依据(150字内，务必完整成句，禁止写半句)", '
            '"confidence": "高/中/低", '
            '"missing": "仍缺失的决定性事件(40字内，无则空字符串)"}'
        )
        try:
            client = LLMClient()
            resp = await client.chat_json(
                [Message(role="user", content=prompt)],
                system="你是推演总裁判，只输出 JSON。",
                # 放宽同 _check_goal_convergence：旧值 400/[:200] 会砍出半句
                schema_name="best_effort_verdict", temperature=0.2, max_tokens=600)
            data = extract_json(extract_text(resp))
            if isinstance(data, dict):
                verdict = str(data.get("verdict", ""))[:400]
                if verdict:
                    missing = str(data.get("missing", ""))[:60]
                    if missing:
                        verdict += f"。仍缺：{missing}"
                    return verdict, str(data.get("confidence", ""))[:10]
        except Exception as e:
            logger.debug("[Orchestrator] 上限兜底裁决失败(忽略): %s", e)
        return "", ""

    def _goal_resolution_payload(self) -> dict | None:
        """锚点（推演前目标）收敛情况，随报告落盘供前端展示。

        未设置推演前目标时返回 None（payload 不携带该键，普通推演零变化）。
        全部 getattr 兜底：object.__new__ 构造的最小实例可能未跑 __init__。
        """
        goals = [str(g) for g in (getattr(self, "_pre_goals", []) or []) if str(g).strip()]
        if not goals:
            return None
        return {
            "goals": goals,
            "converged": bool(getattr(self, "_goal_converged", False)),
            "resolution": getattr(self, "_goal_resolution", "") or "",
            "converged_round": int(getattr(self, "_goal_converged_round", 0) or 0),
            "checks": int(getattr(self, "_goal_check_count", 0) or 0),
            "last_gap": getattr(self, "_goal_last_gap", "") or "",
            # 上限兜底方向性裁决（收敛强化 L3）：True=resolution 为方向性结论
            # （非完全收敛），confidence 为裁判置信度（高/中/低）
            "best_effort": bool(getattr(self, "_best_effort", False)),
            "confidence": getattr(self, "_best_effort_confidence", "") or "",
        }

    async def _phase5_report(self) -> None:
        _current_phase.set("report")
        # 修复（P2）：phase5 此前无取消检查——用户在报告阶段点取消仍会
        # 烧完整个 LLM 报告生成。进入即检查，取消信号直接中断。
        self._check_cancel()
        self._log("report", "阶段5: 报告生成开始")

        from .reporter import compute_objective_verdict, generate_report
        # 修复（E6）：客观裁决——judge() 此前只有优化器在用，主报告的胜负结论
        # 与阈值判定无一致性机制。现对终局状态跑确定性裁决，注入报告 prompt
        # 并随 payload 落盘（前端/API 可展示权威胜负，叙事不得与之矛盾）。
        verdict = None
        if self._rule_engine is not None and self._states:
            try:
                verdict = compute_objective_verdict(self._rule_engine, self._states)
            except Exception as e:
                logger.debug("[Orchestrator] 客观裁决计算失败(忽略): %s", e)
        # ── 架构改造·阶段 3：模拟模式分叉 ──
        # 描述性/预测型问题（"6个月后的世界局势"）走 forecast 模式：报告
        # 裁决注入降级为量化参照，报告重心回到回答核心问题；竞争型问题
        # （"谁胜出"）维持 game 模式胜负框架。判定与收敛检查/导演反馈/
        # 评估层 D4 共用 goal_utils.is_descriptive_goal（单一事实源）。
        _simulation_mode = ("forecast"
                            if _is_descriptive_goal(getattr(self, "_pre_goals", []))
                            else "game")
        report = await generate_report(
            session=self.session,
            graph=self.graph,
            rounds=getattr(self, "_simulation_rounds", []),
            log_fn=self._log,
            preprocessor=getattr(self, "_preprocessor", None),
            pre_goals=getattr(self, "_pre_goals", []),
            states=getattr(self, "_states", None),
            thresholds=self._rule_engine.pack.get("thresholds", {}) if self._rule_engine else None,
            goal_resolution=getattr(self, "_goal_resolution", ""),
            personality_log=getattr(self, "_personality_log", []),
            verdict=verdict,
            # 修复（第二轮审计）：补传注册中心与规则引擎——注册中心提供
            # 实体频次/保留理由（LLM 判断核心博弈者的关键信号），规则引擎
            # 提供 negative_metrics（因果归因极性）与 initial_metrics（权威
            # 初值）。旧版两者都不传 → 概览只剩图谱人格、归因极性失准。
            entity_registry=getattr(self, "_entity_registry", None),
            rule_engine=self._rule_engine,
            simulation_mode=_simulation_mode,
        )
        self.session.report = report

        report_payload = {
            "summary": report.summary,
            "key_events": report.key_events,
            "risk_alerts": report.risk_alerts,
            "recommendations": report.recommendations,
            "causal_summary": report.causal_summary,
            "stage_narratives": report.stage_narratives,
            "conclusion": report.conclusion,
        }
        # 阶段 3：模拟模式随报告落盘——前端/API 可明示本报告按胜负框架
        # （game）还是局势预测框架（forecast）生成；score_from_payload
        # 回测时亦可据此核对模式与目标类型是否匹配。
        report_payload["simulation_mode"] = _simulation_mode
        # 锚点收敛情况随报告落盘（前端报告页展示"核心锚点收敛了吗、结论
        # 是什么"）——旧版 _goal_resolution 只注入 LLM prompt，用户看不到
        # 结构化结论，只能自己在叙事正文里淘。
        _grp = self._goal_resolution_payload()
        if _grp is not None:
            report_payload["goal_resolution"] = _grp
        if self._rule_engine is not None and self._states:
            report_payload["quantified"] = True
            report_payload["domain"] = self._rule_engine.domain
            report_payload["final_states"] = {
                eid: {"name": st.name, "metrics": st.metrics,
                      "history": st.history[-60:],
                      "alive": self._rule_engine.is_alive(st)}
                for eid, st in self._states.items()
            }
            # 修复（E6）：客观裁决随报告落盘——胜负事实的确定性来源
            if verdict:
                report_payload["verdict"] = verdict
                self._log("report", f"客观裁决已注入: {verdict.get('summary', '')}")
        # ── 架构改造·阶段 1：质量评估评分卡 ──
        # 回答"这次推演比上次好还是差"——五维度确定性打分，随 payload 落盘
        # （前端/API 可展示）；action_stats 一并落盘使历史会话可重评。
        # 评估失败绝不影响主报告（try 包裹 + debug 日志）。
        try:
            from strategy_forge.core.deduction_eval import compute_action_stats, evaluate_deduction
            _rounds = getattr(self, "_simulation_rounds", []) or []
            report_payload["action_stats"] = compute_action_stats(_rounds, self._states or {})
            _quality = evaluate_deduction(
                rounds=_rounds,
                states=self._states or {},
                verdict=verdict,
                report_summary=report.summary,
                report_conclusion=report.conclusion,
                pre_goals=getattr(self, "_pre_goals", []),
                goal_resolution=_grp,
                # 审查修复 #1：评估层按实际运行模式打分——forecast 会话
                # 不再被误报"低报/模式错配"（与报告框架同源，单一事实源）。
                simulation_mode=_simulation_mode,
            )
            report_payload["quality"] = _quality
            _top = f"；{_quality['flags'][0]}" if _quality.get("flags") else ""
            self._log("report",
                      f"质量评估: {_quality['overall']} ({_quality['grade']}){_top}")
        except Exception as e:
            logger.debug("[Orchestrator] 质量评估失败(忽略): %s", e)
        self.store.update(self.session.id,
                          report_json=_json.dumps(report_payload, ensure_ascii=False))
        self._log("report", f"报告生成完成: {report.summary}")
