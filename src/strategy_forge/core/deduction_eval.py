"""推演质量评估层 —— 对推演结果做确定性打分（架构改造·阶段 1）。

背景：StrategyForge 长期无法回答"什么是好的推演"——一次 30 轮推演跑完，
没有任何手段判断这次比上次好还是差，所有机制（人格演化 / ToM / 准则 /
ODE / 导演反馈）都是凭信仰添加的。本模块给出确定性质量评分卡：零 LLM
调用、可复现、可用于跨会话比较（"这次比上次好在哪"）。

五维度（加权，缺失自动重归一）：
  1. 叙事-裁决一致性 (0.30) —— 报告叙事与客观裁决是否吻合（"两张皮"核心病灶）
  2. 行动-指标耦合   (0.25) —— 叙事的强结果断言是否有真实指标变化背书；
     阶段 2 起优先消费行动构建时的逐行动一致性标记（metadata["outcome"]，
     mark_action_outcome 单一事实源），按过度声称率精确打分；旧数据退回
     聚合口径（强断言总数 vs 决定性变化总数）
  3. 结果合理性      (0.20) —— 胜利条件可达性 + 淘汰率健康度
  4. 目标-模式匹配   (0.15) —— 描述性问题是否被强套胜负框架
  5. 机制效率        (0.10) —— 行动量是否产出决定性变化（空转检测）

阶段 3 模拟模式分叉（评估层审查修复 #1）：D1/D4 按 simulation_mode
（game/forecast）打分——forecast 模式下报告按设计不强套胜负框架、
客观裁决降级为量化参照，不再误报"低报/模式错配"。旧 payload 无该键
默认 game（旧语义不变，回测可比）。

无指标层分叉（质量审查修复）：叙事域会话没有量化指标层（states 恒空、
决定性指标变化结构性为零），D2/D5 旧版对其恒给 35/50 结构性误罚——
三个 forecast 会话 quality 分毫不差 54.5/"较差"、毫无区分度即此病灶。
现 compute_action_stats 产出 metric_layer 标记：False 时 D2/D5 剔除，
改评维度 6"推演充分度"（轮数 × 行动密度，过早收敛的单薄报告会被标出）。

设计原则：
  - 纯函数：输入推演产物（rounds/states/verdict/报告文本），输出评分卡；
    不调用 LLM，不产生新的不确定性（评估器自身绝不能成为新的噪声源）。
  - 保守告警：只报明确问题，模糊情形给中性分，避免制造误报。
  - 优雅降级：某维度无法计算（叙事模式无裁决 / 旧 payload 缺 action_stats）
    时返回 None 并从加权中剔除，剩余维度重归一。
"""
from __future__ import annotations

import contextlib
from typing import Any

# 强结果断言关键词：叙事出现这些词即声称某事已成，须有真实指标变化背书。
# 保守选取——只含高置信度结果动词，避免"讨论/研究/关注"等弱词误判。
_STRONG_OUTCOME_KW = (
    "完成", "达成", "获胜", "胜利", "击溃", "封锁", "吞并", "掌控",
    "占领", "屈服", "投降", "破产", "垮台", "夺权", "垄断", "合并", "独立",
)
# 决定性指标变化阈值：|delta| ≥ 此值才计一次"决定性变化"（过滤 observe 等微调）
_DECISIVE_DELTA = 8.0

# 维度权重（缺失维度自动重归一，故权重只需保证相对比例）
_DIM_WEIGHTS = {
    "narrative_verdict": 0.30,
    "action_metric": 0.25,
    "outcome": 0.20,
    "goal_mode": 0.15,
    "mechanism": 0.10,
    "sufficiency": 0.10,  # 无量化层会话的替代维度（推演充分度）
}


# ── 兼容工具：rounds/actions/states 既可是引擎对象，也可是 payload dict ──

def _act_field(a: Any, key: str, default: Any = "") -> Any:
    """从 SimulationAction 对象或 dict（payload 重建路径）读字段。"""
    if isinstance(a, dict):
        return a.get(key, default)
    return getattr(a, key, default)


def _round_actions(r: Any) -> list:
    if isinstance(r, dict):
        return r.get("actions", []) or []
    return getattr(r, "actions", []) or []


def _get_metric(st: Any, m: str) -> float:
    """从 EntityState 对象或 payload 状态 dict 读指标。"""
    if st is None:
        return 0.0
    if isinstance(st, dict):
        return float((st.get("metrics") or {}).get(m, 0.0))
    try:
        return float(st.get_metric(m))
    except Exception:
        return 0.0


def _history(st: Any) -> list:
    if st is None:
        return []
    if isinstance(st, dict):
        return st.get("history") or []
    return getattr(st, "history", None) or []


# ── 行动级结果一致性标记（量化路径行动构建时调用，单一事实源）──

def mark_action_outcome(content: str, deltas: dict | None) -> dict:
    """对单个行动做叙事-结果一致性标记。

    content 是决策 LLM 在行动时写下的叙事（结果未知时写的），deltas 是本轮
    规则引擎结算的真实增量。判定：
      consistent — 有强结果断言且有决定性指标变化背书
      overclaim  — 有强结果断言但本轮无任何决定性指标变化（叙事跑在机制前）
      neutral    — 无强结果断言（不可评，不代表一致）

    下划线前缀键为内部交互标记（_intel_exposed 等），非真实指标，不计入。
    """
    text = str(content or "")
    claim = any(kw in text for kw in _STRONG_OUTCOME_KW)
    decisive = False
    for k, v in (deltas or {}).items():
        if str(k).startswith("_"):
            continue
        try:
            if abs(float(v)) >= _DECISIVE_DELTA:
                decisive = True
                break
        except (TypeError, ValueError):
            continue
    if not claim:
        verdict = "neutral"
    elif decisive:
        verdict = "consistent"
    else:
        verdict = "overclaim"
    return {"strong_claim": claim, "decisive": decisive, "verdict": verdict}


# ── 行动统计（实时评估与 payload 落盘共用，支撑历史回测）──

def compute_action_stats(rounds: list, states: dict) -> dict:
    """行动-叙事统计：总动作数 / 强结果断言数 / 决定性指标变化数 /
    已标记行动数 / 已标记含强断言行动数 / 过度声称行动数。

    随报告 payload 落盘（action_stats 键），使历史会话也能重评 D2/D5。
    marked/overclaims 来自行动构建时写入的 metadata["outcome"]（阶段 2
    过程耦合）；旧数据无此键时 marked=0，D2 退回聚合口径。
    marked_claims（审查修复 #2）：标记行动中携带强结果断言的子集——
    D2 过度声称率的精确分母（中性行动不可能过度声称，不应稀释比率）。
    """
    total = 0
    claims = 0
    marked = 0
    marked_claims = 0
    overclaims = 0
    rounds_executed = 0
    for r in rounds or []:
        _rn = r.get("round_number", 0) if isinstance(r, dict) else getattr(r, "round_number", 0)
        with contextlib.suppress(TypeError, ValueError):
            rounds_executed = max(rounds_executed, int(_rn))
        for a in _round_actions(r):
            total += 1
            content = str(_act_field(a, "content", "") or "")
            if any(kw in content for kw in _STRONG_OUTCOME_KW):
                claims += 1
            meta = _act_field(a, "metadata", None)
            if isinstance(meta, dict) and isinstance(meta.get("outcome"), dict):
                marked += 1
                outcome = meta["outcome"]
                if outcome.get("strong_claim"):
                    marked_claims += 1
                if outcome.get("verdict") == "overclaim":
                    overclaims += 1
    decisive = 0
    for st in (states or {}).values():
        for h in _history(st):
            try:
                if abs(float(h.get("delta", 0))) >= _DECISIVE_DELTA:
                    decisive += 1
            except (TypeError, ValueError, AttributeError):
                continue
    # metric_layer：本会话是否存在量化指标层。叙事域会话 states 恒空且
    # 行动无 outcome 标记（mark_action_outcome 仅量化路径调用），决定性
    # 指标变化结构性为零——D2/D5 旧版按"行动空转/叙事跑在机制前"误罚
    # （三个 forecast 会话 quality 恒 54.5/较差 即此病灶）。metric_layer=False
    # 时 D2/D5 剔除，改评 _dim_sufficiency。判据取 states 非空 **或** 存在
    # 逐行动标记（任一即量化路径）；payload 无 states 的旧报告按
    # final_states 键同判（score_from_payload 传入）。
    return {"total": total, "strong_claims": claims, "decisive_changes": decisive,
            "marked": marked, "marked_claims": marked_claims, "overclaims": overclaims,
            "rounds_executed": rounds_executed or len(rounds or []),
            "metric_layer": bool(states) or marked > 0}


# ── 维度 1：叙事-裁决一致性 ──

def _dim_narrative_verdict(report_text: str, verdict: dict | None,
                           simulation_mode: str = "game") -> dict | None:
    """报告叙事是否与客观裁决吻合。叙事模式（无 verdict）返回 None。

    复用 reporter._claims_victory（单一事实源，含判据引用排除与否定前缀
    保护），避免逻辑分叉。核心检测"叙事称某方胜出、裁决却无达标方"。

    审查修复 #1：forecast 模式（阶段 3）下报告按设计不强套胜负框架、
    裁决降级为量化参照——"叙事未提胜利但裁决有达标方"是预期行为，
    不再报"低报"。矛盾检测（叙事称胜出、裁决无达标方）不受模式影响：
    叙事不得与权威裁决矛盾（E6 契约）。
    """
    if verdict is None:
        return None
    from strategy_forge.engine.reporter import _claims_victory
    claims = _claims_victory(report_text or "")
    winners = verdict.get("winners") or []
    flags: list[str] = []
    if claims and not winners:
        score = 30.0
        flags.append("叙事含胜出断言，客观裁决却无达标方——叙事与裁决矛盾")
    elif claims and winners:
        score = 85.0
    elif not claims and winners:
        if simulation_mode == "forecast":
            # 按设计：报告重心在回答核心问题，裁决达标方仅作量化参照
            score = 90.0
        else:
            score = 70.0
            flags.append("客观裁决有达标方，叙事未提胜利——低报")
    else:
        score = 95.0
    return {"score": score, "flags": flags}


# ── 维度 2：行动-指标耦合 ──

def _dim_action_metric(stats: dict) -> dict | None:
    """叙事的强结果断言是否有真实指标变化背书。断言多而变化少 = 叙事跑在机制前。

    优先口径（阶段 2 过程耦合）：行动构建时已做逐行动一致性标记
    （metadata["outcome"]），直接按过度声称率打分——精确到行动。
    审查修复 #2：分母取含强结果断言的已标记行动（marked_claims）而非
    全部标记行动——中性行动（无强断言、不可能过度声称）越多越稀释
    比率，会掩盖严重过度声称。旧 payload（action_stats 无 marked_claims
    字段）退回旧分母（全部标记行动），保持历史回测可比。
    无任何行动（total==0）时返回 None——没有行动就无从评估。
    无量化指标层（metric_layer=False，叙事域会话）时返回 None——"决定性
    指标变化"结构性为零，强断言必然"无背书"，属结构性误罚而非质量问题。
    """
    if int(stats.get("total", 0)) == 0:
        return None
    if not stats.get("metric_layer", True):
        return None
    marked = int(stats.get("marked", 0))
    if marked > 0:
        oc = int(stats.get("overclaims", 0))
        mc = stats.get("marked_claims")
        mc = int(mc) if mc is not None else marked  # 旧 payload：旧分母
        if mc <= 0:
            # 标记行动全为中性（无强断言）：无从评估。mark_action_outcome
            # 单一事实源下 overclaim 必蕴含 strong_claim，故 oc 必为 0 → 中性高分。
            return {"score": 90.0, "flags": []}
        rate = oc / mc
        # 无过度声称 → 90；全部过度声称 → 35（线性）
        score = 90.0 - 55.0 * rate
        flags: list[str] = []
        if oc > 0:
            flags.append(f"{oc}/{mc} 个行动叙事过度声称（强结果断言但无决定性指标变化）")
        return {"score": round(score, 1), "flags": flags}
    c = int(stats.get("strong_claims", 0))
    m = int(stats.get("decisive_changes", 0))
    if c == 0:
        return {"score": 75.0, "flags": ["叙事克制（无强结果断言），耦合度不可评"]}
    if m == 0:
        return {"score": 35.0,
                "flags": [f"叙事含 {c} 处强结果断言，却无任何决定性指标变化——叙事跑在机制前"]}
    ratio = min(c, m) / max(c, m)
    score = 50.0 + 45.0 * ratio
    flags: list[str] = []
    if ratio < 0.3:
        flags.append(f"强断言({c})与决定性变化({m})差距大，耦合弱")
    return {"score": round(score, 1), "flags": flags}


# ── 维度 3：结果合理性 ──

def _dim_outcome(verdict: dict | None, states: dict) -> dict | None:
    """胜利条件可达性 + 淘汰率健康度。叙事模式（无 verdict）返回 None。

    无达标方时检测"接近达标却无一达标"——阈值偏苛的信号（geo_strategy
    旧 60/60/60 即此类：榜首差 ~1 点却无人达标）。
    """
    if verdict is None:
        return None
    winners = verdict.get("winners") or []
    eliminated = verdict.get("eliminated") or []
    entities = verdict.get("entities") or []
    total = len(entities)
    flags: list[str] = []
    if winners:
        score = 85.0
        flags.append(f"存在 {len(winners)} 个达标方，结果可判定")
    else:
        score = 65.0
        targets = verdict.get("targets") or {}
        if targets:
            best = 1.0  # 最接近达标者的平均相对缺口
            for e in entities:
                st = (states or {}).get(e.get("entity_id"))
                if st is None:
                    continue
                sfs: list[float] = []
                for m, thr in targets.items():
                    thr = float(thr)
                    if thr <= 0:
                        continue
                    val = _get_metric(st, m)
                    sfs.append(max(0.0, (thr - val) / thr))
                if sfs:
                    best = min(best, sum(sfs) / len(sfs))
            if best < 0.10:
                score = 55.0
                flags.append(f"最接近者仅差 {best * 100:.0f}% 达标却无一达标——胜利阈值可能偏苛")
            elif best > 0.40:
                score = 70.0
                flags.append("距胜利条件差距大，结果反映真实分化")
    if total > 0:
        rate = len(eliminated) / total
        if rate > 0.6:
            score = min(score, 55.0)
            flags.append(f"淘汰率 {rate * 100:.0f}% 过高，对抗可能过激")
        elif rate > 0.4:
            flags.append(f"淘汰率 {rate * 100:.0f}% 偏高")
    return {"score": round(score, 1), "flags": flags}


# ── 维度 4：目标-模式匹配 ──

def _dim_goal_mode(pre_goals: list | None, verdict: dict | None,
                   goal_resolution: dict | None,
                   simulation_mode: str = "game") -> dict | None:
    """描述性/预测型问题是否被强套胜负框架。无目标返回 None。

    审查修复 #1：forecast 模式（阶段 3 模拟模式分叉）下 verdict 的存在
    是设计使然——报告裁决注入降级为量化参照、收敛/导演反馈已放宽，
    不构成"模式错配"。game 模式 / 旧 payload（无 simulation_mode）保持
    旧 frame 判定（描述性问题 + 有裁决 → 错配告警）。
    """
    from strategy_forge.core.goal_utils import is_descriptive_goal
    if not pre_goals:
        return None
    desc = is_descriptive_goal(pre_goals)
    frame = verdict is not None
    flags: list[str] = []
    if simulation_mode == "forecast":
        score = 90.0
        flags.append("描述性/预测型问题按 forecast 模式处理——模式匹配（客观裁决作量化参照）")
    elif desc and frame:
        score = 60.0
        flags.append("描述性/预测型问题被套入胜负框架——模式错配（收敛与导演反馈应放宽压力）")
    elif desc and not frame:
        score = 90.0
        flags.append("描述性问题且未强套胜负框架——模式匹配")
    elif frame:
        score = 85.0
    else:
        score = 80.0
    if isinstance(goal_resolution, dict):
        checks = int(goal_resolution.get("checks", 0) or 0)
        if goal_resolution.get("converged") is False and checks >= 3:
            flags.append(f"核心问题经 {checks} 次检查仍未收敛——建议调整模式或阈值")
    return {"score": score, "flags": flags}


# ── 维度 5：机制效率 ──

def _dim_mechanism(stats: dict) -> dict | None:
    """行动量是否产出决定性变化（空转检测）。无动作返回 None。

    无量化指标层（metric_layer=False）时返回 None——零决定性变化是
    结构性必然而非空转（同 _dim_action_metric 注）。
    """
    a = int(stats.get("total", 0))
    m = int(stats.get("decisive_changes", 0))
    if a == 0:
        return None
    if not stats.get("metric_layer", True):
        return None
    flags: list[str] = []
    if m == 0:
        score = 50.0
        flags.append(f"{a} 个行动零决定性指标变化——行动空转")
        return {"score": score, "flags": flags}
    per = a / m
    if per > 6:
        score = 60.0
        flags.append(f"平均 {per:.1f} 个行动才一次决定性变化——行动效率偏低")
    else:
        score = 85.0
    return {"score": score, "flags": flags}


# ── 维度 6：推演充分度（无量化层会话的替代维度）──

def _dim_sufficiency(stats: dict) -> dict | None:
    """无指标层会话（叙事域）的"推演深度够不够"评估。

    D2/D5 依赖指标层、无指标层时整体剔除，本维度顶上：轮数 × 行动密度。
    实测病灶：3 轮早收会话（39 个行动）与 13/17 轮会话在旧评分卡上同被
    结构性误罚成 54.5/较差，毫无区分度——过早收敛的单薄报告恰恰最需要
    被质量信号标出来。有指标层会话不评本维度（D2/D5 已覆盖深度信号，
    避免重复计分）。
    """
    rnds = int(stats.get("rounds_executed", 0) or 0)
    a = int(stats.get("total", 0))
    if rnds <= 0 and a == 0:
        return None
    apr = a / rnds if rnds else 0.0
    flags: list[str] = []
    if rnds and rnds < 4:
        score = 50.0
        flags.append(f"推演仅 {rnds} 轮即收束（{a} 个行动，{apr:.1f} 个/轮）——"
                     f"覆盖单薄，核查是否过早收敛")
    elif rnds and apr < 3:
        score = 65.0
        flags.append(f"行动密度偏低（{apr:.1f} 个/轮 × {rnds} 轮）——推演深度有限")
    else:
        score = 85.0
        if rnds:
            flags.append(f"{rnds} 轮 / {a} 个行动（{apr:.1f} 个/轮）——覆盖充分")
    return {"score": round(score, 1), "flags": flags}


# ── 汇总 ──

def _grade(overall: float) -> str:
    if overall >= 85:
        return "优秀"
    if overall >= 70:
        return "良好"
    if overall >= 55:
        return "合格"
    return "较差"


def _assemble(dims: list[tuple[str, str, dict | None]], stats: dict) -> dict:
    active = [(name, key, res) for name, key, res in dims if res is not None]
    if not active:
        return {"overall": 0.0, "grade": "无数据", "dimensions": [],
                "flags": ["无可评估维度（推演产物不足）"], "stats": stats}
    tw = sum(_DIM_WEIGHTS[k] for _, k, _ in active)
    overall = (sum(res["score"] * _DIM_WEIGHTS[k] for _, k, res in active) / tw) if tw else 0.0
    dimensions = [
        {"name": name, "weight": _DIM_WEIGHTS[k], "score": round(res["score"], 1),
         "flags": res["flags"]}
        for name, k, res in active
    ]
    flags = [f for _, _, res in active for f in res["flags"]]
    # 无指标层会话的评分卡透明化：明示哪些维度被剔除、为什么
    if stats and stats.get("metric_layer") is False:
        flags.insert(0, "无量化指标层（叙事域会话）——行动-指标耦合/机制效率"
                        "不可评已剔除，改评推演充分度")
    return {"overall": round(overall, 1), "grade": _grade(overall),
            "dimensions": dimensions, "flags": flags, "stats": stats}


def evaluate_deduction(
    rounds: list,
    states: dict,
    verdict: dict | None,
    report_summary: str = "",
    report_conclusion: str = "",
    pre_goals: list | None = None,
    goal_resolution: dict | None = None,
    simulation_mode: str = "game",
) -> dict:
    """对一次推演做确定性质量评分（实时路径，全数据）。

    参数：
      rounds          SimulationRound 列表（含 actions 叙事 + state_delta）
      states          {entity_id: EntityState}（终局，含 history 客观变化）
      verdict         compute_objective_verdict 产出（叙事模式可为 None）
      report_summary  报告叙事正文
      report_conclusion 报告结论
      pre_goals       推演前目标列表
      goal_resolution 收敛情况 payload（_goal_resolution_payload 产出）
      simulation_mode 阶段 3 模拟模式（game/forecast）——D1/D4 按实际
      运行模式打分；默认 "game" 向后兼容（审查修复 #1）

    返回评分卡：{overall, grade, dimensions[], flags[], stats}
    """
    stats = compute_action_stats(rounds, states)
    report_text = f"{report_summary or ''}\n{report_conclusion or ''}"
    dims = [
        ("叙事-裁决一致性", "narrative_verdict",
         _dim_narrative_verdict(report_text, verdict, simulation_mode)),
        ("行动-指标耦合", "action_metric", _dim_action_metric(stats)),
        ("结果合理性", "outcome", _dim_outcome(verdict, states)),
        ("目标-模式匹配", "goal_mode",
         _dim_goal_mode(pre_goals, verdict, goal_resolution, simulation_mode)),
        ("机制效率", "mechanism", _dim_mechanism(stats)),
    ]
    if not stats.get("metric_layer", True):
        # 无量化层会话：D2/D5 已剔除，推演充分度顶上（避免重复计分，
        # 有指标层会话不加此维度）
        dims.append(("推演充分度", "sufficiency", _dim_sufficiency(stats)))
    return _assemble(dims, stats)


def score_from_payload(payload: dict) -> dict:
    """从已落盘的 report_json 重评历史会话（跨会话比较用）。

    payload 无原始 rounds：action_stats（新报告随附）提供 D2/D5；旧 payload
    缺 action_stats 时 D2/D5 降级缺失，仅评 D1/D3/D4（仍可比）。

    阶段 3 起 payload 随附 simulation_mode（game/forecast）——D1/D4 按
    实际运行模式重评；旧 payload 无此键默认 game（旧语义，回测可比）。
    """
    verdict = payload.get("verdict")
    final_states = payload.get("final_states") or {}
    has_stats = isinstance(payload.get("action_stats"), dict)
    stats = payload.get("action_stats") if has_stats else compute_action_stats([], final_states)
    gr = payload.get("goal_resolution") or {}
    # 旧落盘 action_stats 无 metric_layer/rounds_executed 键（本修复前生成）：
    # 按同口径推断——叙事 payload 无 final_states 且无行动标记 → 无指标层
    # （消除存量会话重评时的同一误罚）；量化 payload 有 final_states → 旧语义。
    # 轮数取 converged_round（收敛轮次 ≈ 实际运行轮数），供充分度维度评估。
    if "metric_layer" not in stats or "rounds_executed" not in stats:
        _patch = dict(stats)
        if "metric_layer" not in _patch:
            _patch["metric_layer"] = bool(final_states) or int(_patch.get("marked", 0)) > 0
        if "rounds_executed" not in _patch and isinstance(gr, dict):
            _cr = int(gr.get("converged_round", 0) or 0)
            if _cr > 0:
                _patch["rounds_executed"] = _cr
        stats = _patch
    pre_goals = gr.get("goals") if isinstance(gr, dict) else None
    simulation_mode = str(payload.get("simulation_mode") or "game")
    report_text = f"{payload.get('summary', '') or ''}\n{payload.get('conclusion', '') or ''}"
    dims = [
        ("叙事-裁决一致性", "narrative_verdict",
         _dim_narrative_verdict(report_text, verdict, simulation_mode)),
        ("行动-指标耦合", "action_metric", _dim_action_metric(stats) if has_stats else None),
        ("结果合理性", "outcome", _dim_outcome(verdict, final_states)),
        ("目标-模式匹配", "goal_mode",
         _dim_goal_mode(pre_goals, verdict, gr, simulation_mode)),
        ("机制效率", "mechanism", _dim_mechanism(stats) if has_stats else None),
    ]
    if not stats.get("metric_layer", True):
        dims.append(("推演充分度", "sufficiency", _dim_sufficiency(stats)))
    return _assemble(dims, stats)
