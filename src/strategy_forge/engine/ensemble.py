"""多次推演聚合（Ensemble）——同一种子材料独立跑 N 次，聚合共识与分布。

动机（实用性评估 P1）：单次推演受会话 RNG 种子与 LLM 采样非确定性影响，
只是众多可能轨迹之一——同一种子两次运行头部玩家可能完全不同。本模块对
N 次独立运行的**客观裁决**（确定性部分）做聚合：

- 每实体 win_score 均值/极差、达标率、淘汰率；
- 跨运行一致的达标方/淘汰方（共识）与高方差方（单次结论不可靠）；
- 各次运行的裁决摘要与结论并列，供人工对照。

聚合只依赖裁决等确定性数据，不依赖叙事文本，因此结果可复现于同一组
运行产出。叙事层面的共识（报告文本对比）不在本模块职责内。

用法：
    result = await run_ensemble(engine, source, n_runs=3)
    # result: {"runs": [...], "entities": [...], "consensus": {...}, ...}
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# 单次运行的报告缺失/失败时仍继续跑完其余运行（聚合只统计成功运行）
_MIN_SUCCESSFUL_RUNS = 1


def aggregate_ensemble(reports: list[dict[str, Any]]) -> dict[str, Any]:
    """聚合多次运行的 report_payload（须含 verdict）为共识/分布结果。

    reports: 每次运行的报告 payload 列表（quantified 模式含 verdict 字段；
    叙事模式或失败运行无 verdict，只计入 runs 概览不参与实体统计）。
    """
    runs: list[dict[str, Any]] = []
    entity_stats: dict[str, dict[str, Any]] = {}

    for idx, rep in enumerate(reports):
        rep = rep if isinstance(rep, dict) else {}
        v = rep.get("verdict") or {}
        runs.append({
            "run": idx + 1,
            "quantified": bool(rep.get("quantified")),
            "winners": list(v.get("winners") or []),
            "eliminated": list(v.get("eliminated") or []),
            "not_met": list(v.get("not_met") or []),
            "summary": str(v.get("summary", "") or ""),
            "conclusion": str(rep.get("conclusion", "") or ""),
        })
        for e in (v.get("entities") or []):
            if not isinstance(e, dict):
                continue
            nm = str(e.get("name") or e.get("entity_id") or "?")
            s = entity_stats.setdefault(nm, {
                "name": nm, "runs": 0, "win_scores": [],
                "success_runs": 0, "eliminated_runs": 0,
            })
            s["runs"] += 1
            try:
                s["win_scores"].append(float(e.get("win_score", 0.0)))
            except (TypeError, ValueError):
                s["win_scores"].append(0.0)
            if e.get("success"):
                s["success_runs"] += 1
            if not e.get("alive", True):
                s["eliminated_runs"] += 1

    n = len(reports)
    entities: list[dict[str, Any]] = []
    for s in entity_stats.values():
        ws = s["win_scores"]
        entities.append({
            "name": s["name"],
            "runs": s["runs"],
            "win_score_mean": round(sum(ws) / len(ws), 4) if ws else 0.0,
            "win_score_min": round(min(ws), 4) if ws else 0.0,
            "win_score_max": round(max(ws), 4) if ws else 0.0,
            "win_score_spread": round(max(ws) - min(ws), 4) if ws else 0.0,
            "success_rate": round(s["success_runs"] / s["runs"], 3) if s["runs"] else 0.0,
            "elimination_rate": round(s["eliminated_runs"] / s["runs"], 3) if s["runs"] else 0.0,
            "stable_winner": bool(s["runs"]) and s["success_runs"] == s["runs"],
            "stable_eliminated": bool(s["runs"]) and s["eliminated_runs"] == s["runs"],
        })
    entities.sort(key=lambda x: (-x["win_score_mean"], x["name"]))

    stable_winners = [e["name"] for e in entities if e["stable_winner"]]
    stable_eliminated = [e["name"] for e in entities if e["stable_eliminated"]]
    high_variance = [
        e["name"] for e in entities
        if not e["stable_winner"] and not e["stable_eliminated"]
        and e["win_score_spread"] >= 0.15
    ]
    consensus: dict[str, Any] = {
        "n_runs": n,
        "stable_winners": stable_winners,
        "stable_eliminated": stable_eliminated,
        "high_variance": high_variance,
    }
    if not stable_winners:
        consensus["headline"] = f"{n} 次运行中无实体达成过胜利条件（或均为叙事模式无裁决）"
    else:
        consensus["headline"] = (
            f"{n} 次运行一致达标方：{'、'.join(stable_winners)}"
            + (f"；高方差方（单次结论不可靠）：{'、'.join(high_variance[:5])}"
               if high_variance else "")
        )
    consensus["note"] = (
        "共识=全部运行结果一致；高方差实体（win_score 极差≥0.15 且非稳定达标/淘汰）"
        "跨运行结局不稳定，其单次推演的胜负判断应视为待验证假设而非结论"
    )
    return {"runs": runs, "entities": entities, "consensus": consensus}


async def run_ensemble(
    engine: Any,
    source_material: str,
    *,
    title_prefix: str = "ensemble",
    config: dict[str, Any] | None = None,
    n_runs: int = 3,
    cancel_event: Any = None,
    log_fn: Any = None,
    progress: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """对同一材料顺序执行 n_runs 次独立推演并聚合。

    engine: DeductionEngine（复用 create_session/start 全管线）。
    每次运行是独立会话（独立 RNG 种子/图谱/LanceDB 表），顺序执行避免
    并发写共享存储。失败运行不中断整体——记入 runs 概览后继续。

    progress: 可选外部进度字典（API 层轮询用），运行中实时更新。
    """
    source_material = str(source_material or "").strip()
    if not source_material:
        raise ValueError("种子材料为空，无法推演")
    n_runs = int(n_runs)
    if n_runs < 2 or n_runs > 10:
        raise ValueError(f"n_runs 须在 2-10 之间（收到 {n_runs}）")

    cfg = dict(config or {})
    session_ids: list[str] = []
    reports: list[dict[str, Any]] = []
    run_errors: list[dict[str, Any]] = []
    cancelled = False

    if progress is not None:
        progress.update({"current_run": 0, "total_runs": n_runs,
                         "session_ids": session_ids, "errors": run_errors})

    for i in range(n_runs):
        if cancel_event is not None and cancel_event.is_set():
            cancelled = True
            if log_fn:
                log_fn("ensemble", f"已取消：完成 {i}/{n_runs} 次运行，聚合部分结果")
            break
        session = engine.create_session(
            f"{title_prefix}-{i + 1}/{n_runs}", source_material, cfg)
        sid = session.id if hasattr(session, "id") else str(session)
        session_ids.append(sid)
        if log_fn:
            log_fn("ensemble", f"第 {i + 1}/{n_runs} 次推演开始: {sid}")
        if progress is not None:
            progress["current_run"] = i + 1
        try:
            # P3-1 修复：cancel_event 透传给 engine——旧版仅在循环顶部检查，
            # 取消信号只能在两次 run 之间被消费；当前 run 已跑 8/10 轮时
            # 取消须等该 run 完整跑完（分钟级延迟）。透传后编排器每轮检查、
            # 立即存 PAUSED 快照退出；该 run 因 status≠complete 计入 errors，
            # 循环顶部下次迭代即 break 聚合部分结果。
            await engine.start(sid, cancel_event=cancel_event)
            row = engine.session_store.get(sid) or {}
            status = str(row.get("status", ""))
            rep_raw = row.get("report_json")
            # session_store.get 已将 report_json 反序列化为 dict
            # （storage/session_store.py get()）；兼容返回原始 JSON 字符串的
            # 替代存储实现。实测教训：只对 str 做 json.loads 会把 dict 误判
            # 为异常，导致"全部运行均未产出报告"的假失败。
            if isinstance(rep_raw, dict):
                rep = rep_raw
            elif isinstance(rep_raw, (str, bytes, bytearray)) and rep_raw:
                try:
                    rep = json.loads(rep_raw)
                except ValueError:
                    rep = {}
            else:
                rep = {}
            if status == "complete" and isinstance(rep, dict) and rep:
                reports.append(rep)
                if log_fn:
                    log_fn("ensemble", f"第 {i + 1}/{n_runs} 次推演完成: {sid}")
            else:
                err = {"run": i + 1, "session_id": sid, "status": status,
                       "error": str(row.get("error", "") or "")[:300]}
                run_errors.append(err)
                if log_fn:
                    log_fn("ensemble",
                           f"第 {i + 1}/{n_runs} 次推演未产出报告: {sid} ({status})")
        except Exception as e:
            logger.warning("[Ensemble] 第 %d 次运行失败: %s", i + 1, e)
            run_errors.append({"run": i + 1, "session_id": sid,
                               "status": "exception", "error": str(e)[:300]})
            if log_fn:
                log_fn("ensemble", f"第 {i + 1}/{n_runs} 次推演异常: {e}")

    if len(reports) < _MIN_SUCCESSFUL_RUNS:
        raise RuntimeError(
            f"全部 {n_runs} 次运行均未产出报告，无法聚合。"
            f"首个错误: {run_errors[0]['error'] if run_errors else '未知'}")

    result = aggregate_ensemble(reports)
    result["session_ids"] = session_ids
    result["errors"] = run_errors
    result["cancelled"] = cancelled
    if log_fn:
        c = result["consensus"]
        log_fn("ensemble", f"聚合完成: {c.get('headline', '')}")
    return result


def _ensemble_path(data_dir: Path, ensemble_id: str) -> Path:
    return Path(data_dir) / "ensembles" / f"{ensemble_id}.json"


def save_ensemble_result(data_dir: Path, ensemble_id: str,
                         result: dict[str, Any]) -> Path:
    """聚合结果落盘（重启后可查）。"""
    p = _ensemble_path(data_dir, ensemble_id)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(result, ensure_ascii=False, indent=1),
                 encoding="utf-8")
    return p


def load_ensemble_result(data_dir: Path, ensemble_id: str) -> dict[str, Any] | None:
    p = _ensemble_path(data_dir, ensemble_id)
    if not p.exists():
        return None
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except Exception:
        logger.warning("[Ensemble] 结果文件损坏: %s", p)
        return None
