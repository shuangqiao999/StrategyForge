"""规则引擎：将 LLM 决策意图映射为量化指标变化，并做存亡/胜负判定。

核心职责：
- 加载规则包（内置领域模板或用户上传的自定义 JSON）
- detect_domain：LLM 领域识别 + 置信度阈值回退叙事
- init_state：按规则包 initial_metrics 创建 EntityState
- resolve_round：基于"轮初快照"统一计算本轮全部 delta（self + target，多方累加），
  由调用方批量应用，避免同轮先手偏差
- is_alive / judge：阈值存亡 + 结构化胜利条件的客观判胜负（解决评估者悖论）

决策契约：
- 单动作（默认，向后兼容 v2.0）：action_type + intensity + target。
- 多动作分配（可选）：budget + actions:[{action_type, weight, target}]，
  按 budget × (weight / Σweight) 把总投入分配给各动作，各动作可带各自 target（多目标）。
  budget=1 时总投入与单动作 intensity=1 等价（量级中性）。
"""
from __future__ import annotations

import json
import logging
import re
from typing import Any

from strategy_forge.core.rule_templates import get_template, list_domains

from .models import EntityState

logger = logging.getLogger(__name__)

# P2-11: 数值支持负号——旧版 `([\d.]+)` 使 "temperature < -5" 这类原子
# 静默解析失败：_parse_condition 丢弃该原子（条件变宽松），_eval_atom
# 返回 False（规则静默死亡），_cond_ghosts 也看不见它（幽灵剔除失效）。
_CONDITION_RE = re.compile(r'\s*(\w+)\s*(<=|>=|!=|==|<|>)\s*(-?[\d.]+)\s*')

# P2-11: 解析失败告警去重（同一条件串在 init 预解析/清洗/运行期多次过此函数）
_COND_PARSE_WARNED: set[str] = set()

# 实体名归一化：去除空白与常见装饰标点，用于 LLM 目标的模糊匹配
_NAME_STRIP_RE = re.compile(r'[\s\u3000""\'\'\"\"\'\'()\[\]（）【】《》、,，.。·\-_—–]+')


def _norm_entity_name(name: str) -> str:
    """归一化实体名：lower + 去空白/装饰标点。'美国(America)' 与 '美国' 可匹配。"""
    return _NAME_STRIP_RE.sub('', str(name or '').lower())


class _NameResolver:
    """实体名解析器：精确 → 归一化 → 唯一包含匹配；未命中时去重 WARNING。

    LLM 决策的 target 常带别名/括号/后缀（如 '美国(America)'、'美军'），
    旧版仅做 lowercase 精确匹配，未命中即静默丢弃 target_effects——
    表现为"决策了但对方指标纹丝不动"。
    """

    def __init__(self, name_to_id: dict[str, str]):
        self._exact: dict[str, str] = {str(n).strip(): eid for n, eid in name_to_id.items()}
        self._norm: dict[str, list[str]] = {}
        for n, eid in name_to_id.items():
            self._norm.setdefault(_norm_entity_name(n), []).append(eid)
        self._warned: set[str] = set()

    def resolve(self, target: str) -> str | None:
        """解析目标名为 entity_id；无法唯一解析时返回 None（并按目标去重告警）。"""
        raw = str(target or '').strip()
        if not raw:
            return None
        if raw in self._exact:
            return self._exact[raw]
        key = _norm_entity_name(raw)
        if not key:
            return None
        cands = self._norm.get(key)
        if cands:
            return cands[0] if len(cands) == 1 else self._ambiguous(raw, cands)
        # 包含匹配：目标名包含某实体名（或反之），且唯一命中
        hits: list[str] = []
        for norm_name, eids in self._norm.items():
            if not norm_name or len(eids) != 1:
                continue
            if norm_name in key or key in norm_name:
                hits.extend(eids)
        if len(hits) == 1:
            return hits[0]
        if raw not in self._warned:
            self._warned.add(raw)
            logger.warning("[RuleEngine] 决策目标无法唯一解析（该目标的对方效应已丢弃）: %r", raw)
        return None

    @staticmethod
    def _ambiguous(raw: str, cands: list[str]) -> str | None:
        logger.warning("[RuleEngine] 决策目标 %r 匹配到多个实体，已丢弃", raw)
        return None


def _normalize_action(a: Any) -> str:
    """将 action 统一为字符串：dict→取 name 字段，str→原样返回。"""
    if isinstance(a, str):
        return a
    if isinstance(a, dict):
        return str(a.get("name", "") or a.get("description", "") or json.dumps(a, ensure_ascii=False))
    return str(a)


class RuleEngine:
    def __init__(self, rule_pack: dict[str, Any]):
        # deepcopy 隔离：_RULE_CACHE 中的模板是跨实例共享的，后续清洗必须作用于副本
        import copy as _copy
        self.pack = _copy.deepcopy(self._with_defaults(rule_pack))
        self.domain = self.pack.get("domain", "generic")
        # P0-1: 阈值键校验——剔除不在本域 metrics 里的孤儿阈值（跨域继承污染，如 market_share）
        _valid_metrics = set(self.pack.get("metrics", []))
        _th = self.pack.get("thresholds", {}) or {}
        _orphan = [k for k in _th if k not in _valid_metrics]
        if _orphan:
            logger.warning("[RuleEngine] 域 '%s' 剔除了 %d 个不在 metrics 里的阈值键: %s",
                           self.domain, len(_orphan), ", ".join(sorted(_orphan)))
            self.pack["thresholds"] = {k: v for k, v in _th.items() if k in _valid_metrics}
        # P0-2: 效应/淘汰配置全量白名单清洗——防止 inherited_from 深合并后跨域污染
        # （幽灵指标 get_metric 默认 0 → 恒真/恒假失真、hard_core 开局判死、权重和失真）。
        self._prune_pack_metrics()
        # Pre-parse static condition strings → structured form for fast eval
        self._parsed_conditions: dict[str, list[list[tuple[str, str, float]]]] = {}
        for cfg in self.pack.get("auto_effects", {}).values():
            c = cfg.get("condition", "")
            if c:
                self._parsed_conditions[c] = self._parse_condition(c)
        for cfg in self.pack.get("conditional_effects", {}).values():
            c = cfg.get("condition", "")
            if c:
                self._parsed_conditions[c] = self._parse_condition(c)

    @staticmethod
    def _parse_condition(condition: str) -> list[list[tuple[str, str, float]]]:
        """Pre-parse 'a<5 and b>2 or c==1' → [[(a,<,5),(b,>,2)], [(c,==,1)]].

        P2-11: 无法解析的原子旧版被静默丢弃——条件组因此变宽松（少一个
        约束）甚至整组消失，规则行为漂移无任何痕迹。现对失败原子记
        去重 WARNING（保持丢弃语义不变，避免改变既有包行为）。
        """
        result: list[list[tuple[str, str, float]]] = []
        for or_part in condition.split(" or "):
            atoms: list[tuple[str, str, float]] = []
            for and_part in or_part.strip().split(" and "):
                ap = and_part.strip()
                if not ap:
                    continue
                m = _CONDITION_RE.match(ap)
                if m:
                    atoms.append((m.group(1), m.group(2), float(m.group(3))))
                elif condition not in _COND_PARSE_WARNED:
                    _COND_PARSE_WARNED.add(condition)
                    logger.warning(
                        "[RuleEngine] 条件原子无法解析（已忽略该原子）: %r（完整条件: %r）",
                        ap, condition)
            if atoms:
                result.append(atoms)
        return result

    # ── 构造 ──
    @classmethod
    def from_domain(cls, domain: str) -> RuleEngine:
        tpl = get_template(domain)
        if tpl is None:
            raise ValueError(f"未知领域规则包: {domain}")
        return cls(tpl)

    @classmethod
    def from_custom(cls, data: dict[str, Any]) -> RuleEngine:
        return cls(data)

    @staticmethod
    def _with_defaults(pack: dict[str, Any]) -> dict[str, Any]:
        p = dict(pack)
        p.setdefault("metrics", list(p.get("initial_metrics", {}).keys()))
        p.setdefault("initial_metrics", dict.fromkeys(p["metrics"], 50.0))
        p.setdefault("metric_ranges", {})
        p.setdefault("thresholds", {})
        p.setdefault("actions", ["observe"])
        p.setdefault("self_effects", {})
        p.setdefault("target_effects", {})
        p.setdefault("conditional_effects", {})
        p.setdefault("delay_effects", {})
        p.setdefault("auto_effects", {})
        # 负向指标（越高越坏，如 fatigue/pollution/polarization）：
        # judge/rollout 的缺省健康度评分必须将其剔除并作为惩罚项，否则"躺平回血"会被误判为优势
        p.setdefault("negative_metrics", [])
        # 公开指标：规则包可声明哪些指标"公开可观察"（其他实体可在决策
        # prompt 中见到其真实值，如公开宣布的产能/支持率）。未声明 = 私有
        # （默认最大信息差——信息差是博弈资源）。
        p.setdefault("public_metrics", [])
        return p

    # ── 访问器 ──
    def metrics(self) -> list[str]:
        return list(self.pack["metrics"])

    def public_metrics(self) -> set[str]:
        """规则包声明为"公开可观察"的指标集合（与 metrics 白名单求交，
        防 inherited_from 深合并后的幽灵键）。未声明 = 全部私有。"""
        allowed = set(self.pack.get("metrics") or [])
        return {str(m) for m in (self.pack.get("public_metrics") or []) if m in allowed}

    def _prune_pack_metrics(self) -> None:
        """P0-2: 效应/淘汰配置全量白名单清洗——防止 inherited_from 深合并后跨域污染。

        背景：_deep_merge 会递归合并祖先域的 elimination / auto_effects /
        conditional_effects 等配置，而 metrics / initial_metrics 是白名单整体覆盖
        （子域优先）。于是产生"幽灵指标"——配置引用了本域 metrics 之外的指标：
        - EntityState.get_metric() 对缺失指标返回默认 0.0，条件表达式恒真/恒假
          （如无 leadership 的域继承 leadership<20 的 command_collapse → 每轮必触发）
        - elimination.hard_core 幽灵键按 0 比较 → 开局即判死，整场推演空转
        - elimination.weights 幽灵权重恒得 0 分 → 权重和 >1，存亡判定失真
        清洗规则：
        - elimination.weights/hard_core：剔除幽灵键；weights 归一化到和为 1
        - auto/conditional_effects：条件引用域外指标 → 整条剔除（条件不可信）；
          效应引用域外指标 → 仅剔除该效应项
        - self/target/delay effects、weather/terrain modifiers、win_targets：剔除幽灵项
        - modules.metric_ownership / ode_engine.equations / opinion_dynamics.target_metrics：剔除幽灵键
        （__init__ 已 deepcopy pack，此处原地修改安全，不会污染 _RULE_CACHE）
        """
        valid = set(self.pack.get("metrics", []))

        def _ok(m: Any) -> bool:
            s = str(m)
            return s in valid or s.startswith("_")

        def _cond_ghosts(cond: Any) -> list[str]:
            """条件串中引用了非本域指标的原子（无法可靠求值）。"""
            ghosts: list[str] = []
            if isinstance(cond, str) and cond:
                for grp in RuleEngine._parse_condition(cond):
                    for metric, _op, _val in grp:
                        if not _ok(metric):
                            ghosts.append(metric)
            return ghosts

        removed: list[str] = []

        # ── elimination ──
        elim = self.pack.get("elimination") or {}
        if elim.get("mode") == "weighted_score":
            weights = elim.get("weights") or {}
            ghost_w = [m for m in weights if not _ok(m)]
            for m in ghost_w:
                del weights[m]
            if ghost_w:
                removed.append(f"elimination.weights 剔除幽灵权重{ghost_w}")
            total = sum(float(w) for w in weights.values())
            if weights and total > 0 and abs(total - 1.0) > 1e-6:
                for m in list(weights):
                    weights[m] = float(weights[m]) / total
                removed.append(f"elimination.weights 归一化({total:.2f}→1.0)")
            hard = elim.get("hard_core") or {}
            ghost_h = [m for m in hard if not _ok(m)]
            for m in ghost_h:
                del hard[m]
            if ghost_h:
                removed.append(f"elimination.hard_core 剔除幽灵项{ghost_h}")

        # ── auto_effects ──
        auto = self.pack.get("auto_effects") or {}
        for label in list(auto.keys()):
            cfg = auto[label] if isinstance(auto[label], dict) else {}
            ghosts = _cond_ghosts(cfg.get("condition", ""))
            if ghosts:
                del auto[label]
                removed.append(f"auto_effects[{label}] 条件引用域外指标{ghosts}，整条剔除")
                continue
            eff = cfg.get("effects") or {}
            ghost_e = [m for m in eff if not _ok(m)]
            for m in ghost_e:
                del eff[m]
            if ghost_e:
                removed.append(f"auto_effects[{label}].effects 剔除幽灵项{ghost_e}")

        # ── conditional_effects ──
        cond_eff = self.pack.get("conditional_effects") or {}
        actions = set(self.actions())
        for key in list(cond_eff.keys()):
            cfg = cond_eff[key] if isinstance(cond_eff[key], dict) else {}
            ghosts = _cond_ghosts(cfg.get("condition", ""))
            if ghosts:
                del cond_eff[key]
                removed.append(f"conditional_effects[{key}] 条件引用域外指标{ghosts}，整条剔除")
                continue
            eff = cfg.get("self_effects") or {}
            ghost_e = [m for m in eff if not _ok(m)]
            for m in ghost_e:
                del eff[m]
            if ghost_e:
                removed.append(f"conditional_effects[{key}].self_effects 剔除幽灵项{ghost_e}")
            bound = cfg.get("action")
            if isinstance(bound, str) and bound and bound != "*" and bound not in actions:
                logger.warning("[RuleEngine] 域 '%s' 条件效应 %s 绑定动作 %r 不在本域 actions（该规则永不触发）",
                               self.domain, key, bound)

        # ── self / target / delay effects ──
        for section in ("self_effects", "target_effects", "delay_effects"):
            for act in list((self.pack.get(section) or {}).keys()):
                cfg = self.pack[section][act]
                if not isinstance(cfg, dict):
                    continue
                if section == "delay_effects" and isinstance(cfg.get("effects"), dict):
                    inner: dict = cfg["effects"]
                elif section == "delay_effects":
                    # 扁平格式（遗留）：metric 键与 delay/delay_rounds 混排。
                    # 调度端 (simulator schedule_delays) 只识别嵌套 {delay, effects}，
                    # 故清洗后必须归一化为嵌套格式，否则该延迟效应被静默丢弃
                    dr = int(cfg.get("delay", cfg.get("delay_rounds", 1)))
                    inner = {k: v for k, v in cfg.items()
                             if k not in ("delay", "delay_rounds", "effects")}
                    ghost = [m for m in inner if not _ok(m)]
                    for m in ghost:
                        del inner[m]
                    if ghost:
                        removed.append(f"delay_effects[{act}] 剔除幽灵项{ghost}")
                    self.pack[section][act] = {"delay": dr, "effects": inner}
                    continue
                else:
                    inner = cfg
                ghost = [m for m in inner if not _ok(m)]
                for m in ghost:
                    del inner[m]
                if ghost:
                    removed.append(f"{section}[{act}] 剔除幽灵项{ghost}")

        # ── weather / terrain modifiers ──
        for section in ("weather_modifiers", "terrain_modifiers"):
            for sel in list((self.pack.get(section) or {}).keys()):
                mods = self.pack[section][sel]
                if isinstance(mods, dict):
                    ghost = [m for m in mods if not _ok(m)]
                    for m in ghost:
                        del mods[m]
                    if ghost:
                        removed.append(f"{section}[{sel}] 剔除幽灵项{ghost}")

        # ── win_targets ──
        wt = self.pack.get("win_targets") or {}
        wt_metrics = wt.get("metrics")
        if isinstance(wt_metrics, dict):
            ghost = [m for m in wt_metrics if not _ok(m)]
            for m in ghost:
                del wt_metrics[m]
            if ghost:
                removed.append(f"win_targets.metrics 剔除幽灵项{ghost}")

        # ── modules（ODE/指标归属/观点动力学目标） ──
        modules = self.pack.get("modules") or {}
        mo = modules.get("metric_ownership")
        if isinstance(mo, dict):
            ghost = [m for m in mo if not str(m).startswith("_") and not _ok(m)]
            for m in ghost:
                del mo[m]
            if ghost:
                removed.append(f"modules.metric_ownership 剔除幽灵项{ghost}")
        ode = modules.get("ode_engine") if isinstance(modules.get("ode_engine"), dict) else {}
        eqs = ode.get("equations")
        if isinstance(eqs, dict):
            ghost = [m for m in eqs if not _ok(m)]
            for m in ghost:
                del eqs[m]
                if isinstance(ode.get("params"), dict):
                    ode["params"].pop(m, None)
            if ghost:
                removed.append(f"modules.ode_engine.equations 剔除幽灵指标{ghost}")
        od = modules.get("opinion_dynamics")
        if isinstance(od, dict) and isinstance(od.get("target_metrics"), list):
            kept = [m for m in od["target_metrics"] if _ok(m)]
            if len(kept) != len(od["target_metrics"]):
                removed.append("modules.opinion_dynamics.target_metrics 剔除幽灵项")
                od["target_metrics"] = kept

        # ── 空壳清理：效应被清洗光的条目整体移除（继承自祖先域的死配置，
        # 如 geo 继承 business 的 invest_rnd delay_effects——rnd 非 geo 指标）──
        for section in ("self_effects", "target_effects", "delay_effects"):
            sec = self.pack.get(section) or {}
            for act in list(sec.keys()):
                cfg = sec[act]
                if not isinstance(cfg, dict):
                    continue
                inner = cfg.get("effects") if section == "delay_effects" else cfg
                if isinstance(inner, dict) and not inner:
                    del sec[act]

        if removed:
            logger.info("[RuleEngine] 域 '%s' 白名单清洗: %s", self.domain, "; ".join(removed))

    def thresholds(self) -> dict[str, float]:
        return dict(self.pack["thresholds"])

    def ranges(self) -> dict[str, Any]:
        return dict(self.pack.get("metric_ranges", {}))

    def actions(self) -> list[str]:
        return [_normalize_action(a) for a in self.pack["actions"]]

    def action_catalog(self) -> str:
        """供决策 prompt 使用的可选动作说明。"""
        _target_hints: dict[str, str] = {
            "partner": "提示：partner 应选择同行业或已知供应链/战略投资关系的实体，不应跨行业随机结盟",
            "diplomacy": "提示：diplomacy 应选择利益相关的可对话方（对手、盟国、冲突方），而非无关第三方",
        }
        lines = []
        for a in self.pack["actions"]:
            a = _normalize_action(a)
            eff = self.pack["self_effects"].get(a, {})
            desc = ", ".join(f"{k}{v:+.0f}" for k, v in eff.items()) or "无直接消耗"
            line = f"- {a}（自身效应: {desc}）"
            if a in _target_hints:
                line += f"\n  {_target_hints[a]}"
            lines.append(line)
        return "\n".join(lines)

    def action_lookup(self) -> dict[str, str]:
        """返回 {name/description → name} 映射，供 action_type 归一化（容忍 LLM 输出中文描述等变体）。"""
        m: dict[str, str] = {}
        for a in self.pack["actions"]:
            name = _normalize_action(a)
            m[name] = name
            if isinstance(a, dict):
                desc = str(a.get("description", "") or "").strip()
                if desc and desc not in m:
                    m[desc] = name
        return m

    # ── 状态初始化 ──
    def init_state(self, entity_id: str, name: str) -> EntityState:
        return EntityState(id=entity_id, name=name, domain=self.domain,
                           metrics={k: float(v) for k, v in self.pack["initial_metrics"].items()})

    # ── 单决策 → 增量 ──
    @staticmethod
    def _eval_cond(condition: str, state: Any) -> bool:
        """简单条件表达式求值器（使用预解析结构）。"""
        if not condition or not isinstance(condition, str):
            return True
        for part in condition.split(" or "):
            subs = part.split(" and ")
            if all(RuleEngine._eval_atom(a, state) for a in subs):
                return True
        return False

    @staticmethod
    def _eval_cond_cached(parsed: list[list[tuple[str, str, float]]], state: Any) -> bool:
        """Evaluate a pre-parsed condition against entity state — no string ops.

        P2-12: 未知指标 fail-closed——_prune_pack_metrics 已在 __init__ 清洗
        包内条件，但 init 后注入的条件/自定义包仍可能引用幽灵指标；
        get_metric 默认 0.0 会让 "<" 类条件恒真。现对不在 state.metrics
        中的非下划线指标判为不满足（下划线前缀是内部标记，维持旧语义）。
        """
        metrics_map = getattr(state, "metrics", None)
        for and_group in parsed:
            ok = True
            for metric, op, val in and_group:
                if (isinstance(metrics_map, dict) and metric not in metrics_map
                        and not metric.startswith("_")):
                    ok = False
                    break
                mv = state.get_metric(metric)
                if op == "<" and not (mv < val):
                    ok = False
                    break
                if op == ">" and not (mv > val):
                    ok = False
                    break
                if op == "<=" and not (mv <= val):
                    ok = False
                    break
                if op == ">=" and not (mv >= val):
                    ok = False
                    break
                if op == "==" and mv != val:
                    ok = False
                    break
                if op == "!=" and mv == val:
                    ok = False
                    break
            if ok:
                return True
        return False

    @staticmethod
    def _eval_atom(atom: str, state: Any) -> bool:
        m = _CONDITION_RE.match(atom.strip())
        if not m:
            return False
        metric, op, val = m.group(1), m.group(2), float(m.group(3))
        # P2-12: 与 _eval_cond_cached 一致的 fail-closed 守卫（未知指标不满足）
        metrics_map = getattr(state, "metrics", None)
        if (isinstance(metrics_map, dict) and metric not in metrics_map
                and not metric.startswith("_")):
            return False
        mv = state.get_metric(metric)
        return {"<": mv < val, ">": mv > val, "<=": mv <= val, ">=": mv >= val,
                "==": mv == val, "!=": mv != val}[op]

    def compute_deltas(self, action: str, intensity: float,
                       env: dict[str, str] | None = None,
                       state: Any = None) -> tuple[dict, dict]:
        intensity = max(0.0, min(1.0, float(intensity)))
        # 指标白名单：只结算规则包 metrics 内指标（下划线前缀的特殊标记如 _intel_exposed 保留），
        # 避免继承动作把跨域指标（如 chip_stock）写回 state。
        _valid = set(self.pack.get("metrics", []))

        def _ok(m: str) -> bool:
            return m in _valid or m.startswith("_")

        self_d = {k: v * intensity for k, v in self.pack["self_effects"].get(action, {}).items() if _ok(k)}
        tgt_d = {k: v * intensity for k, v in self.pack["target_effects"].get(action, {}).items() if _ok(k)}
        # 状态依赖条件效应。匹配规则：
        # - cfg 带显式 "action" 字段 → 仅该动作触发（"*" = 任意动作均触发的全局条件）；
        #   替代旧版纯 key.startswith(action) 前缀匹配——后者要求键名以动作名为前缀，
        #   导致 desperate_defense/blitzkrieg_fatigue 等 25+ 条精心设计的规则永不触发，
        #   且 invest_rd_catchup 同时命中 invest/invest_rd 产生歧义叠加。
        # - 无 action 字段 → 保留旧版前缀匹配（向后兼容自定义规则包）。
        if state is not None:
            for key, cfg in self.pack.get("conditional_effects", {}).items():
                bound = cfg.get("action")
                if isinstance(bound, str) and bound:
                    if bound != "*" and bound != action:
                        continue
                elif not key.startswith(action):
                    continue
                cond = cfg.get("condition", "")
                parsed = self._parsed_conditions.get(cond)
                ok = self._eval_cond_cached(parsed, state) if parsed else self._eval_cond(cond, state)
                if ok:
                    for k, v in cfg.get("self_effects", {}).items():
                        if _ok(k):
                            self_d[k] = self_d.get(k, 0.0) + v * intensity
        if env:
            for key, sel in (("weather_modifiers", env.get("weather")),
                             ("terrain_modifiers", env.get("terrain"))):
                mods = self.pack.get(key, {}).get(sel or "", {})
                for k, v in mods.items():
                    if not _ok(k):
                        continue
                    self_d[k] = self_d.get(k, 0.0) + v * intensity
        return self_d, tgt_d

    def evaluate_auto_effects(self, states: dict[str, EntityState]) -> dict[str, dict[str, float]]:
        """每轮自动效应：按实体评估条件，返回逐实体增量。

        metric_ownership 去重：标记为 "ode" 的指标由 ODE 模块连续演化；
        若某 auto_effect 与该指标的 ODE 方程同名（旧版自动效应迁移残留），
        则跳过该效应中的同名指标，避免同一动力学每轮双重结算。
        不同名的危机响应类 auto_effect（如 supply_chain_collapse）不受影响。
        """
        result: dict[str, dict[str, float]] = {}
        auto = self.pack.get("auto_effects", {})
        if not auto:
            return result
        _modules = self.pack.get("modules", {}) or {}
        _ode_owned = {m for m, w in (_modules.get("metric_ownership", {}) or {}).items()
                      if w == "ode" and not str(m).startswith("_")}
        _ode_eqs = (_modules.get("ode_engine", {}) or {}).get("equations", {}) or {}
        # 指标白名单（与 compute_deltas 一致）：_prune_pack_metrics 已在初始化时
        # 清洗幽灵条目，此处为运行期 pack 被外部修改的防御层
        _valid = set(self.pack.get("metrics", []))
        for eid, st in states.items():
            deltas: dict[str, float] = {}
            for _label, cfg in auto.items():
                cond = cfg.get("condition", "")
                parsed = self._parsed_conditions.get(cond)
                if parsed:
                    ok = self._eval_cond_cached(parsed, st)
                elif cond:
                    ok = self._eval_cond(cond, st)
                else:
                    ok = True
                if ok:
                    for metric, delta in cfg.get("effects", {}).items():
                        if metric not in _valid and not str(metric).startswith("_"):
                            continue
                        if metric in _ode_owned and _ode_eqs.get(metric) == _label:
                            logger.debug("[RuleEngine] auto 效应 %s 的指标 %s 已由 ODE(%s) 演化，跳过双重结算",
                                         _label, metric, _ode_eqs.get(metric))
                            continue
                        deltas[metric] = deltas.get(metric, 0.0) + float(delta)
            if deltas:
                result[eid] = deltas
        return result

    # ── 整轮交互解算（基于快照，批量应用由调用方负责） ──
    def resolve_round(self, snapshot_states: dict[str, EntityState],
                      decisions: list[dict[str, Any]], name_to_id: dict[str, str],
                      env: dict[str, str] | None = None,
                      collect_interactions: bool = False):
        """计算本轮全部 delta；collect_interactions=True 时额外返回逐 (actor→target) 归因，
        供因果链(硬档)写入图谱。默认仅返回合并 delta，向后兼容。"""
        result: dict[str, dict[str, float]] = {}
        interactions: list[dict[str, Any]] = []

        # 模糊名称解析（精确 → 归一化 → 唯一包含），替代旧版仅 lowercase 精确匹配
        resolver = _NameResolver(name_to_id)

        def _add(eid: str, d: dict[str, float]) -> None:
            bucket = result.setdefault(eid, {})
            for k, v in d.items():
                bucket[k] = bucket.get(k, 0.0) + v

        for dec in decisions:
            actor = dec.get("actor_id")
            if actor is None or actor not in snapshot_states:
                continue
            for action, sub_intensity, target in self._iter_subactions(dec):
                if sub_intensity <= 0:
                    continue
                self_d, tgt_d = self.compute_deltas(action, sub_intensity, env,
                                                       state=snapshot_states.get(actor))
                _add(actor, self_d)
                if tgt_d:
                    # 支持逗号分隔的多目标（LLM 偶尔输出 "A,B"）；逐目标解析并各自生效
                    for raw_t in re.split(r'[,，、;；]', target) if target else []:
                        raw_t = raw_t.strip()
                        if not raw_t:
                            continue
                        tid = resolver.resolve(raw_t)
                        if tid and tid != actor and tid in snapshot_states:
                            _add(tid, tgt_d)
                            if collect_interactions:
                                interactions.append({"actor": actor, "target": tid,
                                                     "action": action, "deltas": dict(tgt_d)})
                        elif raw_t:
                            logger.debug("[RuleEngine] target 未解析/已出局: %s", raw_t)
        if collect_interactions:
            return result, interactions
        return result

    @staticmethod
    def _iter_subactions(dec: dict[str, Any]):  # generator — no return type annotation to avoid typing complexity
        """将决策展开为 [(action_type, sub_intensity, target), ...] 的生成器。"""
        def _legacy():
            try:
                intensity = max(0.0, min(1.0, float(dec.get("intensity", 0.5))))
            except (TypeError, ValueError):
                intensity = 0.5
            yield (str(dec.get("action_type", "observe")), intensity,
                   str(dec.get("target", "") or "").strip())

        actions = dec.get("actions")
        if not isinstance(actions, list) or not actions:
            yield from _legacy()
            return
        try:
            budget = max(0.0, min(1.0, float(dec.get("budget", dec.get("intensity", 0.5)))))
        except (TypeError, ValueError):
            budget = 0.5
        parsed: list[tuple[str, float, str]] = []
        for a in actions:
            if not isinstance(a, dict):
                continue
            act = str(a.get("action_type", "observe"))
            try:
                w = max(0.0, float(a.get("weight", 0.0)))
            except (TypeError, ValueError):
                w = 0.0
            parsed.append((act, w, str(a.get("target", "") or "").strip()))
        if not parsed:
            yield from _legacy()
            return
        total = sum(w for _a, w, _t in parsed)
        if total <= 0:
            n = len(parsed)
            for act, _w, tgt in parsed:
                yield (act, budget / n, tgt)
        else:
            for act, w, tgt in parsed:
                yield (act, budget * (w / total), tgt)


    # ── 存亡 ──
    def is_alive(self, state: EntityState) -> bool:
        elim = self.pack.get("elimination")
        if elim and elim.get("mode") == "weighted_score":
            weights = elim.get("weights", {})
            hard = elim.get("hard_core", {})
            score = sum(state.get_metric(m) * w for m, w in weights.items())
            threshold = float(elim.get("threshold_score", 30.0))
            if score < threshold:
                return False
            return all(state.get_metric(m) > float(floor) for m, floor in hard.items())
        return state.is_alive(self.pack["thresholds"])

    # ── 缺省健康度（无结构化胜利条件时使用）──
    def health_score(self, state: EntityState) -> float:
        """全指标平均健康度，但剔除负向指标（negative_metrics）并作为乘法惩罚。

        旧版直接平均全部指标/100——fatigue 等"越高越坏"的指标被正向计分，
        导致耗尽的实体反而得分更高、系统性地奖励保守观望。
        现：win = mean(正向指标)/100 × (1 - 0.5 × mean(负向指标)/100)。
        """
        neg = set(self.pack.get("negative_metrics", []) or [])
        pos_vals, neg_vals = [], []
        for m, v in state.metrics.items():
            # 修复（P2）：下划线前缀为内部标记（如旧快照残留的 _intel_exposed），
            # 不是真实指标，不参与健康度计分
            if m.startswith("_"):
                continue
            (neg_vals if m in neg else pos_vals).append(float(v))
        base = (sum(pos_vals) / len(pos_vals) / 100.0) if pos_vals else 0.0
        if neg_vals:
            base *= max(0.0, 1.0 - 0.5 * (sum(neg_vals) / len(neg_vals) / 100.0))
        return max(0.0, min(1.0, base))

    # ── 结构化胜利条件 → 客观判胜负 ──
    def judge(self, state: EntityState, win_target: dict[str, Any] | None) -> dict[str, Any]:
        alive = self.is_alive(state)
        targets = (win_target or {}).get("metrics") or {}
        logic = (win_target or {}).get("threshold_logic", "all")

        if targets:
            checks, ratios = [], []
            for m, thr in targets.items():
                val = state.get_metric(m)
                thr = float(thr)
                checks.append(val >= thr)
                ratios.append(min(1.0, val / thr) if thr > 0 else (1.0 if val > 0 else 0.0))
            win_score = sum(ratios) / len(ratios) if ratios else 0.0
            if logic == "any":
                success = any(checks)
            elif logic == "weighted_score":
                success = win_score >= 0.5
            else:
                success = all(checks)
        else:
            win_score = self.health_score(state)
            success = alive

        if not alive:
            success = False
        win_score = max(0.0, min(1.0, win_score))

        # cost：关键指标(阈值约束项)相对初值的损耗均值
        init = self.pack["initial_metrics"]
        losses = []
        for m in self.pack["thresholds"]:
            i = float(init.get(m, 100.0))
            if i > 0:
                losses.append(max(0.0, (i - state.get_metric(m)) / i))
        cost = round(sum(losses) / len(losses), 4) if losses else round(1.0 - win_score, 4)

        return {"success": bool(success), "win_score": round(win_score, 4),
                "cost": cost, "alive": alive}

    # ── 领域识别（LLM） ──
    @staticmethod
    async def detect_domain(text: str, chat_client: Any, confidence_floor: float = 0.6) -> str:
        from strategy_forge.core.llm_client import Message

        from ._utils import extract_json, extract_text

        options = "\n".join(
            f"- {d['domain']}: {d.get('name', d['domain'])}" for d in list_domains())
        _detect_base = (
            "判断以下文本最适合哪个推演领域，并给出 0-1 的置信度。\n\n"
            f"## 可选领域\n{options}\n- narrative: 无明确量化领域 / 纯叙事文学\n\n"
            "## 示例\n"
            '文本："A国与B国在边境爆发激烈交火，双方投入大量装甲部队..."\n'
            '→ {"domain": "military", "confidence": 0.92}\n'
            '文本："市场竞争激烈，新兴品牌通过价格战和社交媒体营销快速占领市场份额"\n'
            '→ {"domain": "business", "confidence": 0.85}\n\n'
            "## 文本\n{text}\n\n"
            '## 输出 JSON（仅 JSON）\n{"domain": "领域标识", "confidence": 0.0到1.0}'
        )
        # 注意：prompt 内含 JSON 示例的花括号，不能用 str.format（会误判为替换字段），
        # 用 replace 注入文本。
        prompt = _detect_base.replace("{text}", text[:4000])
        try:
            # P3-1: temperature 0.1→0——领域分类是确定性任务，非零温度使
            # 同一材料跨次识别结果可能漂移（换域即换规则包，推演不可复现）
            resp = await chat_client.chat_json([Message(role="user", content=prompt)],
                                          system="你是领域分类器，只输出 JSON。", schema_name="domain_detect", temperature=0)
            data = extract_json(extract_text(resp))
            if isinstance(data, dict):
                dom = str(data.get("domain", "narrative"))
                conf = float(data.get("confidence", 0.0))
                if get_template(dom) is not None and conf >= confidence_floor:
                    return dom
        except Exception as e:
            logger.warning("[RuleEngine] detect_domain 失败，回退叙事: %s", e)
        return "narrative"
