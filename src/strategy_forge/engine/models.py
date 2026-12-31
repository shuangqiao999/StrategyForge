"""Deduction Engine — 推演引擎数据模型"""
from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime
from enum import StrEnum
from typing import Any


class DeductionPhase(StrEnum):
    ONTOLOGY = "ontology"
    GRAPH = "graph"
    AGENTS = "agents"
    SIMULATION = "simulation"
    REPORT = "report"
    COMPLETE = "complete"
    FAILED = "failed"


class SessionStatus(StrEnum):
    CREATED = "created"
    ONTOLOGY_RUNNING = "ontology_running"
    GRAPH_RUNNING = "graph_running"
    AGENTS_RUNNING = "agents_running"
    SIMULATING = "simulating"
    REPORTING = "reporting"
    COMPLETE = "complete"
    PAUSED = "paused"
    FAILED = "failed"
    OPTIMIZING = "optimizing"
    # P2-1（API 区）：优化器用户取消的终态——保留部分报告；不在
    # _RUNNING_STATUSES 内，会话可再次启动/优化
    CANCELLED = "cancelled"


@dataclass
class EntityTypeDef:
    name: str
    description: str = ""
    properties: list[str] = field(default_factory=list)


@dataclass
class RelationTypeDef:
    name: str
    description: str = ""
    from_type: str = ""
    to_type: str = ""


@dataclass
class Ontology:
    entities: list[EntityTypeDef] = field(default_factory=list)
    relations: list[RelationTypeDef] = field(default_factory=list)


@dataclass
class GraphEntity:
    id: str
    name: str
    type: str
    description: str = ""
    properties: dict[str, Any] = field(default_factory=dict)


@dataclass
class GraphRelation:
    source_id: str
    target_id: str
    relation: str
    weight: float = 1.0
    evidence: str = ""


@dataclass
class DeductionAgentProfile:
    entity_id: str
    name: str
    persona: str
    background: str = ""
    goals: list[str] = field(default_factory=list)
    relationships: dict[str, str] = field(default_factory=dict)
    system_prompt_extra: str = ""
    entity_type: str = ""
    # 规则注册表：每条反思规则带 source/charge/effectiveness 等生命周期信息。
    # system_prompt_extra 保留为其派生影子字符串（join 的 rule.text），向后兼容旧读写点。
    _rule_registry: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class SimulationAction:
    agent_id: str
    action_type: str  # "post", "reply", "decision", "interact", "observe"
    target_id: str = ""
    content: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)
    timestamp: str = ""


@dataclass
class SimulationRound:
    round_number: int
    actions: list[SimulationAction] = field(default_factory=list)
    state_delta: dict[str, Any] = field(default_factory=dict)


@dataclass
class DeductionReport:
    session_id: str
    summary: str = ""
    key_events: list[dict[str, Any]] = field(default_factory=list)
    agent_trajectories: dict[str, list[str]] = field(default_factory=dict)
    risk_alerts: list[str] = field(default_factory=list)
    recommendations: list[str] = field(default_factory=list)
    raw_graph_stats: dict[str, Any] = field(default_factory=dict)
    causal_summary: list[str] = field(default_factory=list)
    stage_narratives: list[dict[str, Any]] = field(default_factory=list)
    # deviation_analysis 死链路已整体移除（prompt/schema 从不要求 → 恒空；
    # payload 键/前端区块/本字段一并清理，质量审查 P2）
    conclusion: str = ""


@dataclass
class DeductionSession:
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    title: str = ""
    source_material: str = ""
    # P2: 书籍资产引用（休眠 API，非空 = 书籍模式：图谱/向量/intel 物化
    # 自书籍资产，source_material 可为空）
    book_id: str = ""
    status: SessionStatus = SessionStatus.CREATED
    phase: DeductionPhase = DeductionPhase.ONTOLOGY
    ontology: Ontology | None = None
    entity_count: int = 0
    relation_count: int = 0
    agent_count: int = 0
    current_round: int = 0
    total_rounds: int = 10
    created_at: str = field(default_factory=lambda: datetime.now().isoformat())
    updated_at: str = field(default_factory=lambda: datetime.now().isoformat())
    error: str = ""
    report: DeductionReport | None = None


@dataclass
class EntityState:
    """通用可量化实体状态（规则包驱动，不绑定具体领域）。

    metrics / 阈值 / 初值 / 取值范围均来自规则包，新增领域只需提供规则包，
    无需修改本类（取代按领域写 Python 子类的做法）。
    """
    id: str
    name: str
    domain: str = "generic"
    metrics: dict[str, float] = field(default_factory=dict)
    history: list[dict[str, Any]] = field(default_factory=list)
    _pending_delays: list[dict[str, Any]] = field(default_factory=list)

    def schedule_delays(self, current_round: int, delay_rounds: int,
                        effects: dict[str, float], src: dict[str, Any] | None = None) -> None:
        """调度延迟效应：在 current_round + delay_rounds 轮结算。

        src：因果归因载荷（如 {"agent_id": ..., "action": ..., "round": ...}），
        到期结算时 simulator 据此回溯源事件写 CAUSED 边——延迟后果不再
        游离于因果图之外（终局状态变化量 > 因果图可解释量的缺口）。
        """
        self._pending_delays.append({
            "apply_round": current_round + int(delay_rounds),
            "effects": dict(effects),
            "src": dict(src or {}),
        })
        if not hasattr(self, "_last_fired"):
            self._last_fired: list[dict[str, Any]] = []

    def resolve_delays(self, current_round: int) -> dict[str, float]:
        """返回本轮到期的延迟效应累加结果，移除已结算项。

        副作用：_last_fired 记录本轮到期项（src + effects），供调用方写因果边；
        无归因 src 的项不入列（保持旧行为语义）。
        """
        result: dict[str, float] = {}
        remaining: list[dict[str, Any]] = []
        fired: list[dict[str, Any]] = []
        for item in self._pending_delays:
            if item["apply_round"] <= current_round:
                for k, v in item["effects"].items():
                    result[k] = result.get(k, 0.0) + v
                if item.get("src"):
                    fired.append({"src": item["src"], "effects": dict(item["effects"])})
            else:
                remaining.append(item)
        self._pending_delays = remaining
        self._last_fired = fired
        return result

    def flush_delays(self) -> dict[str, float]:
        """末轮冲刷：结算全部剩余待决延迟并清空队列。

        修复（P3）：apply_round 超过 total_rounds 的延迟在正常 resolve_delays
        语义下永远不会到期，旧版静默丢失（如末轮调度的"2 轮后生效"效应）。
        推演结束时由 simulator 调用，确保已调度的后果不会无声蒸发。
        冲刷项同样入 _last_fired（带 src 者），因果边与结算口径一致。
        """
        result: dict[str, float] = {}
        fired: list[dict[str, Any]] = []
        for item in self._pending_delays:
            for k, v in item["effects"].items():
                result[k] = result.get(k, 0.0) + v
            if item.get("src"):
                fired.append({"src": item["src"], "effects": dict(item["effects"])})
        self._pending_delays = []
        self._last_fired = fired
        return result

    def get_metric(self, name: str) -> float:
        return self.metrics.get(name, 0.0)

    def apply_delta(self, name: str, delta: float, lo: float = 0.0, hi: float = 100.0,
                    round_number: int = 0) -> float:
        # 修复（P2）：下划线前缀键是内部交互标记（如 _intel_exposed，供
        # _grant_intel_bonuses 在交互层判定），不是真实指标。旧版将其写入
        # metrics/history → 经 to_prompt_context 泄漏进决策 LLM prompt、
        # 污染 health_score；且 bulk 路径（≥20 实体）只结算白名单真实指标，
        # 两路径行为不一致。标记只应在 interactions 层流转，绝不进 state。
        if name.startswith("_"):
            return self.metrics.get(name, 0.0)
        old = self.metrics.get(name, 0.0)
        new = max(lo, min(hi, old + delta))
        self.metrics[name] = new
        # 修复（P2 history 语义统一）：只记录真实发生的变化，且 delta 记实际
        # 变化量（与 _bulk_apply_deltas 的 dv=new-old 语义对齐）。旧版钳制
        # 命中时记录"delta=5, old=100, new=100"的自相矛盾条目。
        actual = new - old
        if actual != 0.0:
            self.history.append({"round": round_number, "metric": name,
                                 "old": round(old, 2), "delta": round(actual, 2),
                                 "new": round(new, 2)})
        if len(self.history) > 500:
            self.history = self.history[-500:]
        return new

    def apply_deltas(self, deltas: dict[str, float], round_number: int = 0,
                     ranges: dict[str, Any] | None = None) -> None:
        ranges = ranges or {}
        for name, delta in deltas.items():
            rng = ranges.get(name, [0.0, 100.0])
            lo, hi = float(rng[0]), float(rng[1])
            self.apply_delta(name, delta, lo, hi, round_number)

    def is_alive(self, thresholds: dict[str, float]) -> bool:
        """任一受阈值约束的指标低于(含等于)其阈值则判定为出局。"""
        for name, floor in (thresholds or {}).items():
            if self.metrics.get(name, 0.0) <= float(floor):
                return False
        return True

    def to_prompt_context(self) -> str:
        # 修复（P2）：过滤下划线前缀内部标记——旧快照恢复的 state 可能残留
        # _intel_exposed 等键，绝不能泄漏进决策 LLM prompt
        return f"{self.name}({self.domain}): " + ", ".join(
            f"{k}={v:.1f}" for k, v in self.metrics.items() if not k.startswith("_"))
