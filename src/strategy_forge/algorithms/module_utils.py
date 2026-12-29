"""Module chain factory — creates and configures algorithm modules from rule pack data."""
from __future__ import annotations

import logging
import math
from typing import Any

import numpy as np

from .base import AlgorithmModule, ModuleContext, arrays_to_states, states_to_arrays
from .fsm_module import FiniteStateMachineModule
from .ode_module import ODEModule
from .opinion_dynamics import OpinionDynamicsModule
from .physics_module import PhysicsModule
from .pipeline_engine import PipelineEngine

logger = logging.getLogger(__name__)


class ConfigValidationError(ValueError):
    """Raised when rules.json configuration is invalid (fail-fast before deduction starts)."""


# ODE preset 子串匹配黑名单：这些 pattern 是常见子串，禁止参与前缀/后缀匹配，
# 避免 supply→supply_chain、resource→energy_resource 之类的巧合命中。
_ODE_SUBSTRING_BLACKLIST = frozenset({"supply", "resource", "resources"})


def _match_ode_preset(metric: str, ode_preset_map: dict[str, str]) -> str | None:
    """精确优先，其次前缀/后缀匹配（pattern 长度≥4 且非黑名单），否则返回 None。"""
    if metric in ode_preset_map:
        return ode_preset_map[metric]
    for pattern, preset in ode_preset_map.items():
        if len(pattern) < 4 or pattern in _ODE_SUBSTRING_BLACKLIST:
            continue
        if metric.startswith(pattern) or metric.endswith(pattern):
            return preset
    return None


# ── Module class registry (maps config keys to concrete classes) ──
_MODULE_CLASSES: dict[str, type[AlgorithmModule]] = {
    "ode_engine": ODEModule,
    "physics_engine": PhysicsModule,
    "opinion_dynamics": OpinionDynamicsModule,
    "finite_state_machine": FiniteStateMachineModule,
}


def build_pipeline(rule_engine: Any) -> PipelineEngine:
    """Build a PipelineEngine with all modules configured from rule pack.

    Reads rules.json modules.pipeline.order for execution order.
    Falls back to [ode_engine, physics_engine] if no pipeline config exists.
    """
    pack: dict[str, Any] = getattr(rule_engine, "pack", {})
    pack_modules: dict[str, Any] = pack.get("modules", {})
    pipeline_cfg: dict[str, Any] = pack_modules.get("pipeline", {})
    metrics: list[str] = pack.get("metrics", [])

    # ODE preset auto-matching (fallback when no equations defined)
    ode_preset_map = {
        "fatigue": "fatigue_recovery", "supply": "supply_consumption",
        "pollution": "pollution_spread", "resources": "resource_depletion",
        "population": "logistic", "economy": "logistic",
        "market_share": "logistic", "cash_flow": "decay", "brand": "logistic",
    }

    engine = PipelineEngine()

    order = pipeline_cfg.get("order", ["ode_engine", "physics_engine"])

    for name in order:
        cls = _MODULE_CLASSES.get(name)
        if cls is None:
            # 未知模块名不再静默跳过（旧版配置拼写错误时整段配置无声失效）
            logger.warning(
                "[ModuleUtils] pipeline order 中未知模块名 '%s'，已跳过"
                "（检查 rules.json modules.pipeline.order 拼写；已注册: %s）",
                name, sorted(_MODULE_CLASSES))
            continue
        cfg = dict(pack_modules.get(name, {}))

        # ODE auto-config: fill equations from preset map if empty
        if name == "ode_engine" and not cfg.get("equations"):
            final_eqs: dict[str, str] = {}
            for metric in metrics:
                preset = _match_ode_preset(metric, ode_preset_map)
                if preset is not None:
                    final_eqs[metric] = preset
                else:
                    logger.debug("[ModuleUtils] metric '%s' 无 ODE preset，导数=0", metric)
            cfg["equations"] = final_eqs

        # physics_engine：合并 physics_params.explosion_sources（提取器兜底面）到静态源。
        # 静态源只经 configure() → _params 这一条路径消费（build_context 不再重复注入
        # trigger_explosion，见该函数内注释），避免同一源每轮双重施加。
        if name == "physics_engine":
            phys_extracted = (pack.get("physics_params") or {}).get("explosion_sources")
            if phys_extracted:
                cfg["explosion_sources"] = list(cfg.get("explosion_sources", [])) + list(phys_extracted)

        # metric_ownership 过滤：规则包用 modules.metric_ownership 声明各指标的连续
        # 演化归属（如 info_war: {"public_trust": "ode"}）。归属 ode 的指标不得同时
        # 是 opinion HK 演化的 target——否则每轮先被 HK 模型猛拉再被 ODE 演化，
        # 违反规则包自己的 ownership 声明（双重演化）。
        if name == "opinion_dynamics":
            ownership = pack_modules.get("metric_ownership", {}) or {}
            ode_owned = {
                m for m, owner in ownership.items()
                if isinstance(m, str) and not m.startswith("_")
                and isinstance(owner, str) and owner == "ode"
            }
            tm = list(cfg.get("target_metrics", []))
            dropped = [m for m in tm if m in ode_owned]
            if dropped:
                logger.warning(
                    "[ModuleUtils] opinion_dynamics target_metrics %s 被 metric_ownership "
                    "声明为 ode 所有，已过滤（避免与 ODE 双重演化）", dropped)
                cfg["target_metrics"] = [m for m in tm if m not in ode_owned]

        module = cls()
        module.configure(cfg)

        # FSM config validation: fail-fast on invalid condition metrics
        if name == "finite_state_machine":
            _validate_fsm_config(cfg, metrics)
            _warn_fsm_initial_satisfaction(cfg, pack)
            _warn_fsm_virtual_threshold_reachability(cfg, pack)

        engine.register(module)

    return engine


_VIRTUAL_FSM_METRICS = frozenset({
    "distance_to_enemy", "distance_to_ally", "distance_to_nearest_entity", "streak",
})

# 由空间坐标实时计算的虚拟距离指标（可达性校验用）
_VIRTUAL_DISTANCE_METRICS = frozenset({
    "distance_to_enemy", "distance_to_ally", "distance_to_nearest_entity",
})


def _pack_box_size(pack: dict) -> float:
    """读取规则包空间盒尺度（modules.physics_engine.box_size，未配置/非法 → 默认 100.0）。

    与 build_context 的散布逻辑同源；不静默修改默认盒大小。"""
    phys_cfg = (pack.get("modules", {}) or {}).get("physics_engine", {}) or {}
    try:
        return float(phys_cfg.get("box_size", 100.0))
    except (TypeError, ValueError):
        return 100.0


def _warn_fsm_virtual_threshold_reachability(cfg: dict, pack: dict) -> None:
    """启动期检查：FSM 虚拟距离条件阈值 vs 空间盒对角线的可达性。

    distance_to_enemy/ally 等是空间盒内随机散布实体间的真实欧氏距离，任意两实体
    距离至多为盒对角线 sqrt(3)*box_size。若 "<"/"<=" 阈值大于对角线，该条件恒真
    ——如默认 box_size=100（对角线 ≈173.2）时 geo_strategy 的 distance_to_enemy<200：
    第 1 轮全员即满足 engage，observe 阶段形同虚设。阈值本身不修改，只告警。
    """
    box_size = _pack_box_size(pack)
    if box_size <= 0:
        return
    diag = math.sqrt(3.0) * box_size
    for rule in cfg.get("transition_rules", []):
        condition = rule.get("condition", {}) or {}
        for metric, op_thr in condition.items():
            if metric not in _VIRTUAL_DISTANCE_METRICS:
                continue
            if not isinstance(op_thr, (list, tuple)) or len(op_thr) != 2:
                continue
            op, thr = op_thr
            try:
                thr_f = float(thr)
            except (TypeError, ValueError):
                continue
            if op in ("<", "<=") and thr_f > diag:
                logger.warning(
                    "[FSM] 域 '%s' 规则 %s → %s：虚拟距离条件 %s %s %s 的阈值超过空间盒"
                    "对角线 %.1f（box_size=%s）——散布距离不可能超过阈值，条件恒真"
                    "（该转移第 1 轮即触发；请调大 modules.physics_engine.box_size "
                    "或调低阈值）",
                    pack.get("domain", "?"), rule.get("from", "?"), rule.get("to", "?"),
                    metric, op, thr, diag, box_size,
                )


def _warn_fsm_initial_satisfaction(cfg: dict, pack: dict) -> None:
    """启动期检查：默认状态的出边转移若在 initial_metrics 下已满足，告警"开局即转移"。

    这类规则使 FSM 首轮就切到 command/目标状态，确定性动作设计形同虚设，
    且阈值与初始值越接近，行为对种子指标噪声越敏感。
    """
    fsm_cfg = cfg
    default_state = str(fsm_cfg.get("default_state", "idle"))
    initial = pack.get("initial_metrics", {}) or {}
    if not initial:
        return
    for rule in fsm_cfg.get("transition_rules", []):
        if rule.get("from", "") != default_state:
            continue
        condition = rule.get("condition", {}) or {}
        real = {m: ot for m, ot in condition.items() if m not in _VIRTUAL_FSM_METRICS}
        if not real:
            continue
        try:
            satisfied = all(
                _cmp(float(initial.get(m, 0.0)), op, float(thr))
                for m, (op, thr) in real.items() if m in initial
            )
        except (TypeError, ValueError):
            continue
        if satisfied:
            logger.warning(
                "[FSM] 域 '%s' 转移 %s → %s 的条件在 initial_metrics 下已满足，"
                "开局即会转移（FSM 确定性阶段可能形同虚设）",
                pack.get("domain", "?"), default_state, rule.get("to", "?"),
            )


def _cmp(val: float, op: str, thr: float) -> bool:
    if op == "<":
        return val < thr
    if op == ">":
        return val > thr
    if op == "<=":
        return val <= thr
    if op == ">=":
        return val >= thr
    if op == "==":
        return abs(val - thr) < 1e-9
    return False


# FSM 条件比较符白名单（与 module_utils._cmp / fsm._match_condition 口径一致）
_VALID_CMPOPS = ("<", ">", "<=", ">=", "==")


def _validate_fsm_config(cfg: dict, metrics: list[str]) -> None:
    """Validate FSM transition_rules condition metrics are in the rule pack."""
    # Virtual / control keys that don't need to be in the rule pack metrics list
    _virtual_metrics = frozenset({
        "distance_to_enemy", "distance_to_ally", "distance_to_nearest_entity",
        "streak",  # FSM historical condition (not a metric)
    })
    metrics_set = set(metrics) | _virtual_metrics
    for rule in cfg.get("transition_rules", []):
        condition = rule.get("condition", {})
        for metric in condition:
            if metric not in metrics_set:
                raise ConfigValidationError(
                    f"FSM transition '{rule.get('from','?')} → {rule.get('to','?')}' "
                    f"references metric '{metric}' which is not in the rule pack metrics "
                    f"{metrics}. Check rules.json transition_rules."
                )
        # 比较符/阈值校验（fail-fast）：未知比较符运行时曾被静默判 True（恒真），
        # 非数值阈值会在 _match_condition 内抛异常——都应在启动期暴露。
        # 空条件是合法语义（无条件转移 / 仅 {"streak": N} 停留计数），不拦截。
        for metric, op_thr in condition.items():
            if metric == "streak":
                continue
            if not isinstance(op_thr, (list, tuple)) or len(op_thr) != 2:
                raise ConfigValidationError(
                    f"FSM transition '{rule.get('from','?')} → {rule.get('to','?')}' "
                    f"condition '{metric}' 应为 [比较符, 阈值] 二元组，实际 {op_thr!r}"
                )
            op, thr = op_thr
            if op not in _VALID_CMPOPS:
                raise ConfigValidationError(
                    f"FSM transition '{rule.get('from','?')} → {rule.get('to','?')}' "
                    f"condition '{metric}' 未知比较符 {op!r}（支持: {sorted(_VALID_CMPOPS)}）"
                )
            try:
                float(thr)
            except (TypeError, ValueError):
                raise ConfigValidationError(
                    f"FSM transition '{rule.get('from','?')} → {rule.get('to','?')}' "
                    f"condition '{metric}' 阈值 {thr!r} 非数值"
                ) from None
    # observe_llm_guard 同样走 _match_condition，一并校验（函数级，独立于
    # transition_rules——guard 可单独配置而无转移规则）
    for g in cfg.get("observe_llm_guard", []):
        if not isinstance(g, dict):
            continue
        op = g.get("op")
        if op is not None and op not in _VALID_CMPOPS:
            raise ConfigValidationError(
                f"observe_llm_guard 未知比较符 {op!r}（支持: {sorted(_VALID_CMPOPS)}）"
            )
        thr = g.get("threshold")
        if thr is not None:
            try:
                float(thr)
            except (TypeError, ValueError):
                raise ConfigValidationError(
                    f"observe_llm_guard 阈值 {thr!r} 非数值"
                ) from None


class _ConditionalModule:
    """运行时条件执行包装——让 build_module_chain 路径获得 PipelineEngine.run
    同等的 pipeline.conditionals 语义。

    生产路径（simulator.apply_round）直接迭代 build_module_chain 返回的列表、
    绕过 PipelineEngine.run——conditionals/REQUIRED_SIGNALS 校验曾是生产死代码，
    自定义规则包用 conditionals 控制模块启停时被静默忽略（所有模块照跑）。
    条件求值复用 PipelineEngine._eval_cond（畸形/不支持操作符 fail-closed）。
    """

    def __init__(self, inner: AlgorithmModule, condition: str) -> None:
        self._inner = inner
        self._condition = condition
        # 透传 finalizer 标记（simulator/调度侧按属性读取）
        self.IS_FINALIZER: bool = bool(getattr(inner, "IS_FINALIZER", False))

    @property
    def name(self) -> str:
        return self._inner.name

    @property
    def description(self) -> str:
        return self._inner.description

    def execute(self, ctx: ModuleContext) -> ModuleContext:
        if not PipelineEngine._eval_cond(self._condition, ctx):
            return ctx
        req = getattr(self._inner, "REQUIRED_SIGNALS", None)
        if req and not self._inner._validate(ctx):
            logger.warning("[ModuleUtils] 模块 %s 缺少前置信号 %s，本轮跳过",
                           self.name, req)
            return ctx
        return self._inner.execute(ctx)


def build_module_chain(rule_engine: Any) -> list[AlgorithmModule]:
    """Backward-compat: returns module list from build_pipeline.

    语义与 PipelineEngine.run 对齐（生产路径 simulator 直接迭代本列表，
    绕过 run()）：order 去重、IS_FINALIZER 排末尾、pipeline.conditionals
    运行时条件执行（_ConditionalModule 包装，fail-closed）。旧版只按 order
    裸取模块——重复名每轮执行两次、finalizer 排序与 conditionals 均为死代码。
    """
    engine = build_pipeline(rule_engine)
    pack: dict[str, Any] = getattr(rule_engine, "pack", {})
    pipeline_cfg: dict[str, Any] = (pack.get("modules", {}) or {}).get("pipeline", {}) or {}
    order: list[str] = list(pipeline_cfg.get("order", ["ode_engine", "physics_engine"]))
    conditionals: dict[str, Any] = pipeline_cfg.get("conditionals", {}) or {}
    if not isinstance(conditionals, dict):
        conditionals = {}

    # 去重：order 中重复模块名旧版会 append 两次 → 该模块每轮执行两次
    seen: set[str] = set()
    uniq_order: list[str] = []
    for name in order:
        if not isinstance(name, str):
            continue
        if name in seen:
            logger.warning("[ModuleUtils] pipeline order 中重复模块名 '%s'，已忽略", name)
            continue
        seen.add(name)
        uniq_order.append(name)

    # IS_FINALIZER 排末尾（对齐 PipelineEngine.run 的自动排序）
    finalizer_set = {n for n in uniq_order
                     if engine.get(n) is not None
                     and getattr(engine.get(n), "IS_FINALIZER", False)}
    ordered = ([n for n in uniq_order if n not in finalizer_set]
               + [n for n in uniq_order if n in finalizer_set])

    result: list[AlgorithmModule] = []
    for name in ordered:
        mod = engine.get(name)
        if mod is None:
            continue
        cond = conditionals.get(f"execute_{name}", "")
        if cond:
            result.append(_ConditionalModule(mod, str(cond)))
        else:
            result.append(mod)
    return result


def build_context(
    states: dict[str, Any],
    rule_engine: Any,
    entity_ids: list[str],
    round_number: int,
    prev_spatial: Any = None,
    prev_fsm_state: Any = None,
    spatial_seed: int | None = None,
) -> ModuleContext:
    """Build a ModuleContext from current EntityState dicts and rule pack config.

    If prev_spatial is provided, spatial state (positions/velocities/forces)
    carries over from the previous round instead of re-initializing.
    If prev_fsm_state is provided (entity_id-keyed dict), seed FSM 跨轮状态.
    spatial_seed: 空间初始散布的 RNG 种子（None=不可复现的随机散布）。
    """
    pack: dict[str, Any] = getattr(rule_engine, "pack", {})
    metric_names: list[str] = pack.get("metrics", [])

    ctx = ModuleContext(round_number=round_number)
    ctx.arrays = states_to_arrays(states, metric_names, entity_ids)

    # Diffusion fields (which metrics are spatial and should be blurred)
    phys_cfg = pack.get("modules", {}).get("physics_engine", {})
    ctx.diffusion_fields = list(phys_cfg.get("diffusion_fields", []))

    # ── 空间初始化：上一轮有状态则沿用 ──
    if prev_spatial is not None:
        ctx.spatial = prev_spatial
    else:
        init_pos = pack.get("initial_positions")
        init_vel = pack.get("initial_velocities")
        init_mass = pack.get("initial_masses")
        init_radius = pack.get("initial_radii")
        # box_size：从规则包 physics 配置读取（modules.physics_engine.box_size），
        # 未配置保持默认 100.0（不静默改默认盒大小——盒尺度决定初始散布范围，
        # 直接影响 FSM 虚拟距离条件的可达性，见 _warn_fsm_virtual_threshold_reachability）。
        box_size = _pack_box_size(pack)
        ctx.spatial.init_from_dict(entity_ids, init_pos, init_vel, init_mass, init_radius,
                                   box_size=box_size, seed=spatial_seed)

    # ── Inject ODE params from rules.json (modules.ode_engine.params) + extractor fallback ──
    ode_cfg = pack.get("modules", {}).get("ode_engine", {})
    ode_params: dict[str, Any] = dict(ode_cfg.get("params", {}))
    extracted = pack.get("ode_params", {})
    if isinstance(extracted, dict) and "params" in extracted:
        ode_params.update(extracted["params"])
    if ode_params:
        # 修复（P1-E8）：旧版把各 metric 的 params 扁平合并进单一 dict，
        # _carrying_capacity/_logistic_rate 等同名键跨指标 last-wins 互相覆盖
        # → 除 military 外所有域的演化速率/承载上限静默偏离 rules.json 显式配置
        # （如 ecology population 配置 K=1000 被 biodiversity 的 100 覆盖）。
        # 现按指标命名空间化：by_metric 存每指标专属参数（ode_module 按指标
        # 构建视图时覆盖全局值）；扁平 ode_params 只保留"跨指标取值一致"的
        # 键作为全局默认，冲突键丢弃并告警。
        by_metric: dict[str, dict[str, float]] = {}
        flat_seen: dict[str, dict[float, int]] = {}
        for metric, param_dict in ode_params.items():
            if not isinstance(param_dict, dict):
                continue
            m_flat: dict[str, float] = {}
            for key, val in param_dict.items():
                ctx_key = key if key.startswith("_") else f"_{key}"
                try:
                    fv = float(val)
                except (TypeError, ValueError):
                    logger.warning("[ModuleUtils] ode param %s.%s=%r 非数值，已忽略",
                                   metric, key, val)
                    continue
                m_flat[ctx_key] = fv
                flat_seen.setdefault(ctx_key, {}).setdefault(fv, 0)
                flat_seen[ctx_key][fv] += 1
            by_metric[metric] = m_flat
        ctx.metadata["ode_params_by_metric"] = by_metric
        flat: dict[str, float] = {}
        for ctx_key, val_counts in flat_seen.items():
            if len(val_counts) == 1:
                flat[ctx_key] = next(iter(val_counts))
            else:
                logger.warning(
                    "[ModuleUtils] ode param %s 跨指标取值不一致 %s — 不作为全局默认注入"
                    "（各指标的专属值仍通过 ode_params_by_metric 生效）",
                    ctx_key, sorted(val_counts))
        ctx.metadata.setdefault("ode_params", {})
        ctx.metadata["ode_params"].update(flat)

    # 爆炸源注入说明（P1 修复）：静态源（modules.physics_engine.explosion_sources 与
    # physics_params.explosion_sources）已由 build_pipeline → configure() 存入
    # PhysicsModule._params["explosion_sources"]，_apply_explosions 会消费该路径。
    # 旧版此处又把同一批静态源注入 ctx.metadata["trigger_explosion"] → 静态源每轮
    # 被双重施加（2× 力）。现 trigger_explosion 只留给动态触发源（行动效果/延迟
    # 爆炸等由其他模块按轮写入），静态源不再在此注入。

    # ── Inject ODE competition groups (modules.ode_engine.params.competition_groups) ──
    competition_groups = (pack.get("modules", {}).get("ode_engine", {}).get("params", {})
                          .get("competition_groups"))
    if competition_groups is None:
        competition_groups = pack.get("competition_groups")
    if competition_groups is not None:
        groups = _resolve_competition_groups(competition_groups, entity_ids)
        if groups is not None:
            ctx.metadata["_competition_groups"] = groups
        else:
            logger.debug("[ModuleUtils] competition_groups 配置格式无效，已忽略")
    else:
        logger.debug("[ModuleUtils] 未配置 competition_groups，competitive_logistic 使用全局池")

    # ── Seed FSM 跨轮状态（entity_id-keyed → 按 entity_ids 对齐为 index 列表）──
    if prev_fsm_state is not None and isinstance(prev_fsm_state, dict):
        fsm_cfg = pack.get("modules", {}).get("finite_state_machine", {})
        default_state = str(fsm_cfg.get("default_state", "idle"))
        states_map = prev_fsm_state.get("states", {}) or {}
        streaks_map = prev_fsm_state.get("streaks", {}) or {}
        obs_map = prev_fsm_state.get("observe_streak", {}) or {}
        stale_map = prev_fsm_state.get("stale_counters", {}) or {}
        ctx.metadata["fsm.state_blob"] = {
            "agent_states": [states_map.get(eid, default_state) for eid in entity_ids],
            "streaks": {
                rf: [m.get(eid, 0) for eid in entity_ids]
                for rf, m in streaks_map.items() if isinstance(m, dict)
            },
            "observe_streak": [obs_map.get(eid, 0) for eid in entity_ids],
            "stale_counters": [stale_map.get(eid, 0) for eid in entity_ids],
        }

    return ctx


def _resolve_competition_groups(
    competition_groups: Any, entity_ids: list[str],
) -> np.ndarray | None:
    """将 competition_groups 配置转换为与 entity_ids 对齐的 int ndarray。

    支持两种格式：
      - dict: {entity_id: group_id(int)}
      - list: 与 entity_ids 等长的 int 列表
    未列出的实体默认归入 0 组。格式非法返回 None。
    """
    n = len(entity_ids)
    groups = np.zeros(n, dtype=np.int64)
    if isinstance(competition_groups, dict):
        for i, eid in enumerate(entity_ids):
            g = competition_groups.get(eid, 0)
            try:
                groups[i] = int(g)
            except (TypeError, ValueError):
                return None
        return groups
    if isinstance(competition_groups, (list, tuple)):
        if len(competition_groups) != n:
            return None
        try:
            groups = np.array([int(g) for g in competition_groups], dtype=np.int64)
        except (TypeError, ValueError):
            return None
        return groups
    return None


def rekey_fsm_blob(blob: Any, entity_ids: list[str]) -> dict[str, Any]:
    """把 FSM 模块输出的 index-aligned state_blob 转成 entity_id-keyed，便于跨轮回注。

    返回 {"states": {eid: state}, "streaks": {rf: {eid: int}},
          "observe_streak": {eid: int}, "stale_counters": {eid: int}}。
    """
    out: dict[str, Any] = {"states": {}, "streaks": {}, "observe_streak": {}, "stale_counters": {}}
    if not isinstance(blob, dict):
        return out
    states = blob.get("agent_states", [])
    obs = blob.get("observe_streak", [])
    stale = blob.get("stale_counters", [])
    streaks = blob.get("streaks", {}) or {}
    for i, eid in enumerate(entity_ids):
        if i < len(states):
            out["states"][eid] = states[i]
        if i < len(obs):
            out["observe_streak"][eid] = obs[i]
        if i < len(stale):
            out["stale_counters"][eid] = stale[i]
    for rf, arr in streaks.items():
        d: dict[str, int] = {}
        if isinstance(arr, (list, tuple)):
            for i, eid in enumerate(entity_ids):
                if i < len(arr):
                    d[eid] = int(arr[i])
        out["streaks"][rf] = d
    return out


def apply_context_results(
    ctx: ModuleContext,
    states: dict[str, Any],
    entity_ids: list[str],
    rule_engine: Any,
) -> None:
    """Write module outputs back into EntityState objects."""
    pack: dict[str, Any] = getattr(rule_engine, "pack", {})
    metric_ranges_raw: dict = pack.get("metric_ranges", {})
    metric_ranges: dict[str, tuple[float, float]] = {}
    for k, v in metric_ranges_raw.items():
        if isinstance(v, (list, tuple)) and len(v) >= 2:
            metric_ranges[k] = (float(v[0]), float(v[1]))
    arrays_to_states(ctx, states, entity_ids, metric_ranges)
