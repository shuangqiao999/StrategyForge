"""P1 修复回归测试：多次推演聚合（ensemble）+ win_score 语义澄清（score_note）。

背景（实用性评估）：单次推演受会话 RNG 种子与 LLM 采样非确定性影响，
同一种子两次运行头部玩家可能完全不同。ensemble 对 N 次独立运行的客观
裁决做确定性聚合（共识/分布/高方差标记），让结论稳健化。
"""
import asyncio
import json
from types import SimpleNamespace

import pytest

from strategy_forge.engine.ensemble import (
    aggregate_ensemble,
    load_ensemble_result,
    run_ensemble,
    save_ensemble_result,
)


def _verdict(entities, winners=None, eliminated=None, not_met=None):
    return {
        "quantified": True,
        "verdict": {
            "winners": winners or [], "eliminated": eliminated or [],
            "not_met": not_met or [],
            "entities": entities,
            "summary": "客观裁决（测试）",
        },
        "conclusion": "测试结论",
    }


def _ent(name, ws, success=False, alive=True):
    return {"name": name, "entity_id": name, "win_score": ws,
            "success": success, "alive": alive, "cost": 0.1}


# ─────────────────── aggregate_ensemble（纯函数） ───────────────────

def test_aggregate_stable_and_variance():
    reports = [
        _verdict([_ent("甲", 0.9, True), _ent("乙", 0.2, alive=False)],
                 winners=["甲"], eliminated=["乙"]),
        _verdict([_ent("甲", 0.85, True), _ent("乙", 0.3, alive=False)],
                 winners=["甲"], eliminated=["乙"]),
        _verdict([_ent("甲", 0.88, True), _ent("乙", 0.25, alive=False)],
                 winners=["甲"], eliminated=["乙"]),
    ]
    out = aggregate_ensemble(reports)
    c = out["consensus"]
    assert c["n_runs"] == 3
    assert c["stable_winners"] == ["甲"]
    assert c["stable_eliminated"] == ["乙"]
    jia = next(e for e in out["entities"] if e["name"] == "甲")
    assert jia["runs"] == 3 and jia["success_rate"] == 1.0
    assert jia["stable_winner"] is True
    assert jia["win_score_min"] == 0.85 and jia["win_score_max"] == 0.9
    assert 0 < jia["win_score_spread"] < 0.15
    yi = next(e for e in out["entities"] if e["name"] == "乙")
    assert yi["stable_eliminated"] is True and yi["elimination_rate"] == 1.0


def test_aggregate_high_variance_flagged():
    """丙：跨运行达标/未达标摇摆且 win_score 极差大 → 高方差（单次结论不可靠）。"""
    reports = [
        _verdict([_ent("丙", 0.9, True)]),
        _verdict([_ent("丙", 0.4)]),
        _verdict([_ent("丙", 0.7)]),
    ]
    out = aggregate_ensemble(reports)
    bing = next(e for e in out["entities"] if e["name"] == "丙")
    assert bing["stable_winner"] is False
    assert bing["win_score_spread"] >= 0.15
    assert "丙" in out["consensus"]["high_variance"]
    assert out["consensus"]["stable_winners"] == []


def test_aggregate_mixed_narrative_runs():
    """叙事模式运行（无 verdict）只计入 runs 概览，不参与实体统计。"""
    reports = [
        {"quantified": False, "summary": "故事"},
        _verdict([_ent("甲", 0.9, True)], winners=["甲"]),
    ]
    out = aggregate_ensemble(reports)
    assert out["consensus"]["n_runs"] == 2
    assert len(out["runs"]) == 2
    assert out["runs"][0]["quantified"] is False
    assert [e["name"] for e in out["entities"]] == ["甲"]


def test_aggregate_empty():
    out = aggregate_ensemble([])
    assert out["consensus"]["n_runs"] == 0
    assert out["entities"] == []


# ─────────────────── run_ensemble（fake engine，无 LLM） ───────────────────

class _FakeEngine:
    """最小引擎替身：create_session/start/session_store，report 由脚本注入。"""

    def __init__(self, reports_by_run, fail_runs=(), cancel_after=None):
        self.reports_by_run = reports_by_run  # list[dict|None]（None=未产出）
        self.fail_runs = set(fail_runs)       # 1-based 运行号 → start 抛异常
        self.cancel_after = cancel_after      # 第 N 次启动后置取消事件
        self.session_store = SimpleNamespace(get=self._get)
        self._rows: dict[str, dict] = {}
        self._created = 0
        self.data_dir = None
        self.last_cancel = None  # 最近一次 start 收到的 cancel_event（透传断言用）

    def create_session(self, title, source, config):
        self._created += 1
        sid = f"sid{self._created:03d}"
        self._rows[sid] = {"status": "created", "report_json": None,
                           "error": "", "title": title}
        return SimpleNamespace(id=sid)

    async def start(self, sid, cancel_event=None):
        # 真实引擎签名（本轮修复：ensemble 透传 cancel_event 给 engine.start，
        # 取消信号才能中断编排器——旧版丢失该参数，取消只在 run 间隙生效）
        self.last_cancel = cancel_event
        if self._created in self.fail_runs:
            raise RuntimeError(f"LLM 故障（运行 {self._created}）")
        if self.cancel_after and self._created >= self.cancel_after:
            # 真实语义：取消信号中断编排器 → 会话不产出报告
            self._cancel.set()
            self._rows[sid]["status"] = "cancelled"
            self._rows[sid]["error"] = "用户取消"
            return
        rep = self.reports_by_run[min(self._created, len(self.reports_by_run)) - 1]
        row = self._rows[sid]
        if rep is None:
            row["status"] = "failed"
            row["error"] = "无报告"
        else:
            row["status"] = "complete"
            # 真实 session_store.get 返回已反序列化的 dict（实测回归：旧版
            # 对 dict 做 json.loads 导致"全部运行均未产出报告"假失败）
            row["report_json"] = rep

    _cancel = None

    def _get(self, sid):
        return self._rows.get(sid)


def _fake_engine(reports, fail_runs=(), cancel_after=None):
    eng = _FakeEngine(reports, fail_runs, cancel_after)
    eng._cancel = asyncio.Event()
    return eng


def test_run_ensemble_aggregates_all_runs():
    rep = _verdict([_ent("甲", 0.9, True)], winners=["甲"])
    eng = _fake_engine([rep, rep, rep])
    out = asyncio.run(run_ensemble(eng, "种子材料", n_runs=3))
    assert out["consensus"]["n_runs"] == 3
    assert out["consensus"]["stable_winners"] == ["甲"]
    assert out["errors"] == [] and out["cancelled"] is False
    assert len(out["session_ids"]) == 3


def test_run_ensemble_continues_after_missing_report():
    rep = _verdict([_ent("甲", 0.9, True)], winners=["甲"])
    eng = _fake_engine([rep, None, rep])
    out = asyncio.run(run_ensemble(eng, "材料", n_runs=3))
    assert out["consensus"]["n_runs"] == 2  # 无报告运行不计入聚合
    assert len(out["errors"]) == 1 and out["errors"][0]["status"] == "failed"
    assert out["consensus"]["stable_winners"] == ["甲"]


def test_run_ensemble_continues_after_exception():
    rep = _verdict([_ent("甲", 0.9, True)], winners=["甲"])
    eng = _fake_engine([rep, rep, rep], fail_runs=(2,))
    out = asyncio.run(run_ensemble(eng, "材料", n_runs=3))
    assert out["consensus"]["n_runs"] == 2
    assert len(out["errors"]) == 1 and out["errors"][0]["status"] == "exception"
    assert out["consensus"]["stable_winners"] == ["甲"]


def test_run_ensemble_cancel_between_runs():
    rep = _verdict([_ent("甲", 0.9, True)], winners=["甲"])
    eng = _fake_engine([rep, rep, rep], cancel_after=2)
    out = asyncio.run(run_ensemble(eng, "材料", n_runs=3,
                                   cancel_event=eng._cancel))
    assert out["cancelled"] is True
    assert eng.last_cancel is eng._cancel, "cancel_event 未透传给 engine.start"
    assert out["consensus"]["n_runs"] == 1  # 第 2 次被取消 → 仅第 1 次计入
    assert len(out["session_ids"]) == 2     # 第 2 次会话已创建但未产出


def test_run_ensemble_all_failed_raises():
    eng = _fake_engine([None, None])
    with pytest.raises(RuntimeError, match="均未产出报告"):
        asyncio.run(run_ensemble(eng, "材料", n_runs=2))


@pytest.mark.parametrize("n", [1, 11, 0])
def test_run_ensemble_invalid_n(n):
    eng = _fake_engine([])
    with pytest.raises(ValueError):
        asyncio.run(run_ensemble(eng, "材料", n_runs=n))


def test_run_ensemble_empty_source_raises():
    eng = _fake_engine([])
    with pytest.raises(ValueError, match="种子材料为空"):
        asyncio.run(run_ensemble(eng, "   ", n_runs=2))


def test_run_ensemble_progress_tracking():
    rep = _verdict([_ent("甲", 0.9, True)], winners=["甲"])
    eng = _fake_engine([rep, rep])
    prog: dict = {}
    asyncio.run(run_ensemble(eng, "材料", n_runs=2, progress=prog))
    assert prog["current_run"] == 2 and prog["total_runs"] == 2
    assert len(prog["session_ids"]) == 2


def test_run_ensemble_string_report_json_fallback():
    """兼容返回原始 JSON 字符串的替代存储实现（json.loads 路径）。"""
    rep = _verdict([_ent("甲", 0.9, True)], winners=["甲"])
    eng = _fake_engine([rep, rep])
    _orig = eng.start

    async def _str_start(sid, cancel_event=None):
        await _orig(sid, cancel_event=cancel_event)
        row = eng._rows[sid]
        if isinstance(row.get("report_json"), dict):
            row["report_json"] = json.dumps(row["report_json"], ensure_ascii=False)

    eng.start = _str_start
    out = asyncio.run(run_ensemble(eng, "材料", n_runs=2))
    assert out["consensus"]["stable_winners"] == ["甲"]


def test_run_ensemble_malformed_report_json_treated_as_no_report():
    """JSON 字符串损坏 → 该次运行记入 errors，不中断整体聚合。"""
    rep = _verdict([_ent("甲", 0.9, True)], winners=["甲"])
    eng = _fake_engine([rep, rep])
    _orig = eng.start

    async def _mixed_start(sid, cancel_event=None):
        await _orig(sid, cancel_event=cancel_event)
        if eng._created == 2:  # 第 2 次运行报告损坏
            eng._rows[sid]["report_json"] = "{broken json"

    eng.start = _mixed_start
    out = asyncio.run(run_ensemble(eng, "材料", n_runs=2))
    assert len(out["errors"]) == 1 and out["errors"][0]["run"] == 2
    assert out["consensus"]["n_runs"] == 1
    assert out["consensus"]["stable_winners"] == ["甲"]


# ─────────────────── 结果落盘 ───────────────────

def test_save_load_roundtrip(tmp_path):
    out = aggregate_ensemble([_verdict([_ent("甲", 0.9, True)], winners=["甲"])])
    save_ensemble_result(tmp_path, "abc123", out)
    loaded = load_ensemble_result(tmp_path, "abc123")
    assert loaded is not None
    assert loaded["consensus"]["stable_winners"] == ["甲"]
    assert load_ensemble_result(tmp_path, "missing") is None


# ─────────────────── P1a：score_note 语义澄清 ───────────────────

class _FakeRuleEngine:
    def __init__(self):
        self.pack = {
            "win_targets": {"metrics": {"strength": 60.0},
                            "threshold_logic": "all"},
        }

    def judge(self, state, win_target):
        return {"success": False, "win_score": 0.987, "cost": 0.1,
                "alive": True}


def test_verdict_carries_score_note():
    from strategy_forge.engine.reporter import compute_objective_verdict
    states = {"e1": SimpleNamespace(name="以色列")}
    v = compute_objective_verdict(_FakeRuleEngine(), states)
    assert v is not None
    assert "score_note" in v
    note = v["score_note"]
    assert "win_score" in note and "不是胜负判据" in note
    # 实测误导场景：win_score=0.987 仍判未达标——note 必须点明高分≠获胜
    assert v["entities"][0]["win_score"] == 0.987
    assert "高≠获胜" in note


def test_quantified_prompt_has_score_rule():
    from strategy_forge.engine.reporter import _REPORT_PROMPT
    assert "win_score/裁决分语义" in _REPORT_PROMPT
    assert "高 win_score ≠" in _REPORT_PROMPT or "win_score 高≠达标" in _REPORT_PROMPT
