"""Finite State Machine module — discrete state transitions for NPC autonomy.

Reduces LLM call overhead by letting agents switch between predefined states
(patrol → alert → attack) based on entity metric thresholds.

States marked as command_states are handed off to LLM for final decision.
All other states produce deterministic actions via action_map, bypassing LLM.
"""
from __future__ import annotations

from typing import Any
import hashlib

import numpy as np

from .base import AlgorithmModule, ModuleContext


def _normalize_counters(raw: Any, n: int) -> list[int]:
    """把（可能来自上一轮的）计数器数据归一化为长度 n 的 int 列表。"""
    if isinstance(raw, dict):
        raw = [raw.get(i, 0) for i in range(n)]
    if isinstance(raw, (list, tuple)) and len(raw) == n:
        return [int(x) for x in raw]
    return [0] * n


class FiniteStateMachineModule(AlgorithmModule):
    """Discrete state transition engine for entity behavior autonomy.

    Reads: ctx.arrays (entity metrics) for threshold evaluation.
    Config: transition_rules, action_map, command_states, default_state.
    Writes: ctx.metadata["fsm.agent_states"], ctx.metadata["fsm.agent_actions"],
            ctx.metadata["fsm.command_states"].
    """

    REQUIRED_SIGNALS: list[str] = []
    OUTPUT_SIGNALS: list[str] = [
        "fsm.agent_states",
        "fsm.agent_actions",
        "fsm.command_states",
    ]

    def __init__(self) -> None:
        self._rules: list[dict[str, Any]] = []
        self._default_state: str = "idle"
        self._action_map: dict[str, dict[str, Any] | None] = {}
        self._command_states: set[str] = {"combat"}
        self._observe_llm_guard: list[dict[str, Any]] = []
        self._observe_stale_rounds: int = 0
        # 非 command 态（含 observe 之外的确定性态）滞留 N 轮后交还 LLM；0=禁用
        self._handoff_stale_rounds: int = 0

    def configure(self, params: dict[str, Any]) -> None:
        self._rules = list(params.get("transition_rules", []))
        self._default_state = str(params.get("default_state", "idle"))
        self._action_map = dict(params.get("action_map", {}))
        command = params.get("command_states", ["combat"])
        self._command_states = set(command if isinstance(command, list) else [command])
        self._observe_llm_guard = list(params.get("observe_llm_guard", []))
        try:
            self._observe_stale_rounds = int(params.get("observe_stale_rounds", 0))
        except (TypeError, ValueError):
            self._observe_stale_rounds = 0
        try:
            self._handoff_stale_rounds = int(params.get("handoff_stale_rounds", 0))
        except (TypeError, ValueError):
            self._handoff_stale_rounds = 0

    @property
    def name(self) -> str:
        return "finite_state_machine"

    @property
    def description(self) -> str:
        return "有限状态机（离散状态转移+动作映射）——降低 NPC 行为决策的 LLM 调用开销"

    def execute(self, ctx: ModuleContext) -> ModuleContext:
        n = len(next(iter(ctx.arrays.values()))) if ctx.arrays else 0
        if n == 0:
            return ctx

        # 从上一轮持久化的状态 blob 恢复（跨轮 streak / observe 计数 / 滞留计数）
        blob = ctx.metadata.get("fsm.state_blob")
        has_blob = isinstance(blob, dict)
        prev_streaks: dict[str, list[int]] = {}
        observe_streak: list[int] = [0] * n
        prev_stale: list[int] = [0] * n
        if has_blob:
            prev_states = blob.get("agent_states", [self._default_state] * n)
            prev_streaks = blob.get("streaks") or {}
            observe_streak = _normalize_counters(blob.get("observe_streak"), n)
            prev_stale = _normalize_counters(blob.get("stale_counters"), n)
        else:
            prev_states = ctx.metadata.get("fsm.agent_states", [self._default_state] * n)

        if isinstance(prev_states, dict):
            prev_states = [prev_states.get(i, self._default_state) for i in range(n)]
        if len(prev_states) != n:
            prev_states = [self._default_state] * n

        new_states = list(prev_states)
        # 两阶段转移（P2 修复）：所有规则基于 prev_states 快照判定，转移意图先收集、
        # 循环结束后统一应用。旧版直接改 new_states 并以其判定后续规则 → 同轮后面的
        # 规则能看到前面规则刚写入的新状态，一轮可链式多跳（idle→alert→attack），
        # 结果依赖规则书写顺序。
        pending_transition: dict[int, str] = {}

        # Maintain per-entity streak counters for historical conditions
        streak_counters: dict[str, list[int]] = {}
        streak_keys: list[str] = []

        for rule in self._rules:
            from_state = rule.get("from", "")
            to_state = rule.get("to", "")
            condition = rule.get("condition", {})
            if not from_state or not to_state:
                continue
            streak_req = condition.get("streak", 1) if isinstance(condition, dict) else 1
            # Include condition fingerprint in streak key to avoid counter collision
            # when multiple rules share the same from→to transition but different conditions
            cond_fprint = hashlib.md5(
                str(sorted(condition.items())).encode()
            ).hexdigest()[:6] if isinstance(condition, dict) else "noop"
            rule_fprint = f"{from_state}->{to_state}.{cond_fprint}"
            if rule_fprint not in streak_counters:
                streak_counters[rule_fprint] = _normalize_counters(prev_streaks.get(rule_fprint), n)
                streak_keys.append(rule_fprint)
            counters = streak_counters[rule_fprint]
            for i in range(n):
                if i in pending_transition or prev_states[i] != from_state:
                    # 快照判定：实体不在 from_state，或本轮已被更早规则决定转移
                    # （等价于"已离开 from_state"）→ streak 计数清零
                    counters[i] = 0
                    continue
                if self._match_condition(ctx, i, condition):
                    counters[i] += 1
                    if counters[i] >= streak_req:
                        # 只登记转移意图，不立即改状态；同一实体多条规则命中时
                        # 声明在前者优先（与旧版 first-match 语义一致）
                        pending_transition[i] = to_state
                        counters[i] = 0
                else:
                    counters[i] = 0

        # 统一应用收集到的转移（每实体每轮至多一跳）
        for i, to_state in pending_transition.items():
            new_states[i] = to_state

        # Persist streak counters in metadata
        for rf in streak_keys:
            ctx.metadata[f"fsm.streak.{rf}"] = streak_counters[rf]

        # 跨轮 observe 计数：连续停留在 observe 则递增，否则清零
        for i in range(n):
            if new_states[i] == "observe":
                observe_streak[i] += 1
            else:
                observe_streak[i] = 0

        # 非 command 态滞留计数：连续停留在同一确定性状态则递增，状态变化/首轮时重置为 1。
        # 用于 handoff_stale_rounds——防止实体被永久锁死在 FSM 确定性动作里
        # （旧版只有 observe 态有交还机制，patrol/retreat 等状态一旦进入便无法回到 LLM 决策）。
        stale_counters: list[int] = [0] * n
        for i in range(n):
            if new_states[i] in self._command_states:
                stale_counters[i] = 0
            elif not has_blob or new_states[i] != prev_states[i]:
                # 首轮（无 blob，无法得知已停留多久）或状态变化 → 视为刚进入
                stale_counters[i] = 1
            else:
                stale_counters[i] = max(1, prev_stale[i]) + 1

        ctx.metadata["fsm.agent_states"] = new_states
        ctx.metadata["fsm.command_states"] = list(self._command_states)

        # Build deterministic actions for non-command agents
        agent_actions: list[dict[str, Any] | None] = []
        for i in range(n):
            state = new_states[i]
            if state in self._command_states:
                agent_actions.append(None)  # handed to LLM
            elif state == "observe":
                if self._observe_handoff(ctx, i, observe_streak[i]):
                    # 指标恶化，或连续 observe 超过阈值时，交还 LLM 重新决策
                    agent_actions.append(None)
                else:
                    agent_actions.append(self._mapped_action(state))
            elif self._guard_triggered(ctx, i) or (
                self._handoff_stale_rounds > 0
                and stale_counters[i] >= self._handoff_stale_rounds
            ):
                # 指标恶化守卫命中，或确定性态滞留过久 → 交还 LLM 重新决策
                agent_actions.append(None)
            else:
                agent_actions.append(self._mapped_action(state))
        ctx.metadata["fsm.agent_actions"] = agent_actions

        # 持久化状态 blob（供下一轮 build_context 回注）
        ctx.metadata["fsm.state_blob"] = {
            "agent_states": new_states,
            "streaks": {rf: streak_counters[rf] for rf in streak_keys},
            "observe_streak": observe_streak,
            "stale_counters": stale_counters,
        }

        return ctx

    def _mapped_action(self, state: str) -> dict[str, Any] | None:
        """按 action_map 生成确定性动作；未映射的状态回退 observe 0.3。"""
        mapped = self._action_map.get(state)
        if mapped is None:
            return {
                "action_type": "observe", "intensity": 0.3,
                "target": "", "rationale": f"[FSM] {state}",
            }
        if isinstance(mapped, dict):
            return {
                "action_type": mapped.get("action_type", "observe"),
                "intensity": float(mapped.get("intensity", 0.5)),
                "target": str(mapped.get("target", "") or ""),
                "rationale": f"[FSM] {state}",
            }
        return None

    def _observe_handoff(self, ctx: ModuleContext, idx: int, observe_rounds: int) -> bool:
        """observe 态实体是否应交还 LLM：指标恶化守卫，或连续 observe 超过阈值。"""
        return self._guard_triggered(ctx, idx) or (
            self._observe_stale_rounds > 0 and observe_rounds >= self._observe_stale_rounds
        )

    def _guard_triggered(self, ctx: ModuleContext, idx: int) -> bool:
        """observe 态实体命中任一 observe_llm_guard 条件即交还 LLM。"""
        for g in self._observe_llm_guard:
            if not isinstance(g, dict):
                continue
            metric = g.get("metric")
            op = g.get("op")
            threshold = g.get("threshold")
            if metric is None or op is None or threshold is None:
                continue
            if self._match_condition(ctx, idx, {metric: [op, threshold]}):
                return True
        return False

    @staticmethod
    def _match_condition(ctx: ModuleContext, idx: int, condition: dict) -> bool:
        """Check if entity idx satisfies all condition thresholds.
        
        Supports virtual spatial metrics:
          - distance_to_enemy / distance_to_ally: computed from ctx.spatial + metadata.

        语义说明：
          - 未知比较符 → False（与 module_utils._cmp 口径一致；旧版静默落到
            末尾 return True，方向恰好相反，会让坏配置"恒真"通过）。
          - 空条件（含仅 {"streak": N}）→ True：表示"无条件转移 / 停留 N 轮
            即转移"，是合法语义，不做拦截。
        """
        # Strip streak before iterating — it's an int, not a (op, threshold) tuple
        cond_pairs = [(m, op_th) for m, op_th in condition.items() if m != "streak"]
        for metric, (op, threshold) in cond_pairs:
            # opponent.<metric>：读取最强对手的指标值
            if metric.startswith("opponent."):
                real_metric = metric[len("opponent."):]
                val = FiniteStateMachineModule._resolve_opponent_metric(ctx, idx, real_metric)
            else:
                val = FiniteStateMachineModule._resolve_metric(ctx, idx, metric)
            if val is None:
                return False
            if op == "<":
                if not (val < float(threshold)):
                    return False
            elif op == ">":
                if not (val > float(threshold)):
                    return False
            elif op == "<=":
                if not (val <= float(threshold)):
                    return False
            elif op == ">=":
                if not (val >= float(threshold)):
                    return False
            elif op == "==":
                if not (abs(val - float(threshold)) < 1e-9):
                    return False
            else:
                # 未知比较符 → False（旧版静默判 True）
                return False
        return True

    # polarization 自动敌我划分阈值：|Δpolarization| > 该值 或 符号相反 → 视为敌人。
    # 量纲说明：规则包 polarization 指标通常为 ±100 量纲，此处硬编码 3.0 使"同队"
    # 判定退化为"符号相同且差距≤3"——与 ±100 量纲失配（几乎任何 |Δ|>3 即判敌）。
    # 规则包目前无对应可配置键；若未来引入应从配置读取而非硬编码。
    _POLARIZATION_ENEMY_GAP: float = 3.0

    @staticmethod
    def _auto_divide_by_polarization(ctx: ModuleContext, idx: int, n: int) -> tuple[list[int], list[int]]:
        """polarization 自动敌我划分：ally 取 enemy 在 others 中的补集（严格互斥）。

        旧版用两个独立判据（异号或 Δ>3 → enemy；Δ≤3 → ally），两集合可重叠：
        如 own=1、other=-0.5 同时命中 enemy（异号）与 ally（|Δ|=1.5≤3）。
        现 ally = others - enemy，保证互斥。polarization 缺失或无法划分出对手时
        兜底"其他实体全为敌人"。返回 (enemy_ids, ally_ids)。
        """
        others = [j for j in range(n) if j != idx]
        polar = ctx.arrays.get("polarization")
        if polar is None or len(polar) != n:
            # Fallback: treat all other entities as enemies
            return list(others), []
        own_pol = float(polar[idx])
        gap = FiniteStateMachineModule._POLARIZATION_ENEMY_GAP
        enemy_ids = [j for j in others if float(polar[j]) * own_pol < 0
                     or abs(float(polar[j]) - own_pol) > gap]
        if not enemy_ids:
            # polarization 均匀导致无法划分出对手 → 兜底把其他实体都视为对手
            return list(others), []
        enemy_set = set(enemy_ids)
        ally_ids = [j for j in others if j not in enemy_set]
        return enemy_ids, ally_ids

    @staticmethod
    def _resolve_metric(ctx: ModuleContext, idx: int, metric: str) -> float | None:
        """Resolve a metric value: real arrays first, then virtual spatial metrics."""
        # Real metric from arrays
        if metric in ctx.arrays:
            arr = ctx.arrays[metric]
            if idx < len(arr):
                return float(arr[idx])
        # Virtual spatial metrics
        sp = ctx.spatial
        n = len(sp.positions)
        if idx >= n:
            return None
        if metric in ("distance_to_enemy", "distance_to_ally"):
            enemy_ids = ctx.metadata.get("fsm.enemy_ids")
            ally_ids = ctx.metadata.get("fsm.ally_ids")
            # Auto-divide when neither is explicitly configured（enemy/ally 互斥）
            if enemy_ids is None and ally_ids is None:
                enemy_ids, ally_ids = FiniteStateMachineModule._auto_divide_by_polarization(ctx, idx, n)
            # Use explicit values when provided
            enemy_ids = enemy_ids if enemy_ids is not None else []
            ally_ids = ally_ids if ally_ids is not None else []
            targets = enemy_ids if "enemy" in metric else ally_ids
            if not targets:
                return None
            valid = [t for t in targets if isinstance(t, int) and 0 <= t < n]
            if not valid:
                return None
            return float(min(np.linalg.norm(sp.positions[idx] - sp.positions[t]) for t in valid))

    @staticmethod
    def _resolve_opponent_metric(ctx: ModuleContext, idx: int, metric: str) -> float | None:
        """读取最强对手的指标值。从 enemy_ids 中找到距离最近的敌人，读取其 metric。"""
        sp = ctx.spatial
        n = len(sp.positions)
        if idx >= n or metric not in ctx.arrays:
            return None
        enemy_ids = ctx.metadata.get("fsm.enemy_ids")
        if enemy_ids is None:
            # 与 _resolve_metric 共用 polarization 自动划分（互斥语义一致）
            enemy_ids, _ = FiniteStateMachineModule._auto_divide_by_polarization(ctx, idx, n)
        if not enemy_ids:
            return None
        # 找距离最近的对手
        min_dist = float("inf")
        nearest = None
        for tidx in enemy_ids:
            # 防护负索引/越界：旧版只查 tidx >= n，负索引会回绕到数组尾部
            # （如 enemy_ids=[-1] 误读最后一个实体的指标）
            if not isinstance(tidx, int) or tidx < 0 or tidx >= n:
                continue
            d = float(np.linalg.norm(sp.positions[idx] - sp.positions[tidx]))
            if d < min_dist:
                min_dist = d
                nearest = tidx
        if nearest is not None and nearest < len(ctx.arrays.get(metric, [])):
            return float(ctx.arrays[metric][nearest])
        return None
