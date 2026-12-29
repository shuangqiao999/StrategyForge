"""Token statistics accumulator with contextvars.

Captures per-session, per-phase, per-round token usage from LLM API responses
without requiring any caller signature changes.
"""
from __future__ import annotations

import contextlib
import contextvars
from dataclasses import dataclass


@dataclass
class TokenStats:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    model: str = ""
    duration_ms: int = 0


_current_session: contextvars.ContextVar[str] = contextvars.ContextVar(
    "token_session", default=""
)
_current_phase: contextvars.ContextVar[str] = contextvars.ContextVar(
    "token_phase", default="unknown"
)
_current_round: contextvars.ContextVar[int] = contextvars.ContextVar(
    "token_round", default=0
)


class TokenAccumulator:
    """Module-level singleton that accumulates token stats per session."""

    def __init__(self) -> None:
        self._stats: dict[str, dict[str, dict[str, TokenStats | dict]]] = {}

    def record(self, session_id: str, phase: str, round_num: int,
               stats: TokenStats) -> None:
        if session_id not in self._stats:
            self._stats[session_id] = {}
        if phase not in self._stats[session_id]:
            self._stats[session_id][phase] = {"total": TokenStats(), "rounds": {}}
        entry = self._stats[session_id][phase]
        tot: TokenStats = entry["total"]
        tot.prompt_tokens += stats.prompt_tokens
        tot.completion_tokens += stats.completion_tokens
        tot.total_tokens += stats.total_tokens
        tot.duration_ms += stats.duration_ms
        if phase == "simulation" and round_num >= 0:
            rounds: dict = entry["rounds"]  # type: ignore[assignment]
            if round_num not in rounds:
                rounds[round_num] = TokenStats()
            rs: TokenStats = rounds[round_num]
            rs.prompt_tokens += stats.prompt_tokens
            rs.completion_tokens += stats.completion_tokens
            rs.total_tokens += stats.total_tokens
            rs.duration_ms += stats.duration_ms

    def get_session_stats(self, session_id: str) -> dict | None:
        phases = self._stats.get(session_id)
        if not phases:
            return None
        total_p = sum(s.prompt_tokens for p in phases.values() for s in [p["total"]])  # type: ignore[union-attr]
        total_c = sum(s.completion_tokens for p in phases.values() for s in [p["total"]])  # type: ignore[union-attr]
        result: dict = {
            "total_prompt_tokens": total_p,
            "total_completion_tokens": total_c,
            "total_tokens": total_p + total_c,
            "phases": {},
            "rounds": {},
        }
        for ph_name, ph_data in phases.items():
            pt: TokenStats = ph_data["total"]  # type: ignore[assignment]
            result["phases"][ph_name] = {
                "prompt": pt.prompt_tokens,
                "completion": pt.completion_tokens,
                "total": pt.total_tokens,
            }
            if ph_name == "simulation":
                rounds_dict: dict = ph_data["rounds"]  # type: ignore[assignment]
                for rnd, rs in sorted(rounds_dict.items()):
                    rts: TokenStats = rs  # type: ignore[assignment]
                    result["rounds"][str(rnd)] = {
                        "prompt": rts.prompt_tokens,
                        "completion": rts.completion_tokens,
                        "total": rts.total_tokens,
                    }
        return result

    def remove_session(self, session_id: str) -> None:
        self._stats.pop(session_id, None)


def _merge_int_section(old: object, new: object) -> dict:
    """{key: {field: int}} 段（phases/rounds）逐 key 逐字段 max 合并。"""
    out = dict(new) if isinstance(new, dict) else {}
    if not isinstance(old, dict):
        return out
    for key, ov in old.items():
        nv = out.get(key)
        if isinstance(ov, dict) and isinstance(nv, dict):
            merged: dict[str, object] = {}
            for f in ("prompt", "completion", "total"):
                try:
                    merged[f] = max(int(ov.get(f, 0) or 0), int(nv.get(f, 0) or 0))
                except (TypeError, ValueError):
                    merged[f] = nv.get(f, ov.get(f, 0))
            out[key] = merged
        elif key not in out:
            out[key] = ov
    return out


def merge_persisted_stats(old: object, new: dict) -> dict:
    """两份 get_session_stats() 输出的逐 key max 合并（取较大者）。

    P3-2: 后端重启后 TokenAccumulator（纯内存）清空，resume 后首次持久化
    会以"仅 resume 后"的统计覆写 DB 中暂停前累计的 token_json，计量系统性
    少计。写入前与 DB 存量合并——重启后内存累计必为 DB 存量的子集，故
    max 语义即"只增不减"。old 非 dict/空时原样返回 new。
    """
    if not isinstance(new, dict):
        return new
    if not isinstance(old, dict) or not old:
        return new
    out = dict(new)
    for k in ("total_prompt_tokens", "total_completion_tokens", "total_tokens"):
        with contextlib.suppress(TypeError, ValueError):
            out[k] = max(int(old.get(k, 0) or 0), int(new.get(k, 0) or 0))
    out["phases"] = _merge_int_section(old.get("phases"), new.get("phases") or {})
    out["rounds"] = _merge_int_section(old.get("rounds"), new.get("rounds") or {})
    return out


accumulator = TokenAccumulator()
