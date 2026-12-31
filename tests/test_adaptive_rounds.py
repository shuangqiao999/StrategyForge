"""自适应轮数 + 推演目标必填 回归测试。

产品规则变更：前端移除轮数设定，轮数降级为"安全上限+收敛早停"——
后端 _resolve_total_rounds 按会话性质解析（显式指定优先/快速模式 5/
有目标 100/无目标兜底 20），解析值回写会话行与 config；/start 入口
硬拦无 pre-goal 会话（无收敛信号，放行即跑满上限无终点）。
离线可跑（不触 LLM/嵌入服务）。
"""
import json

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from strategy_forge.api.routes import router as forge_router

# ── _resolve_total_rounds 单元 ──

class _ConfigStore:
    """可配置 config_json 的假 store（记录 update 调用）。"""

    def __init__(self, config):
        self._config = config
        self.updates: list[dict] = []

    def get(self, sid):
        return {"id": sid, "config_json": self._config}

    def update(self, sid, **kw):
        self.updates.append(kw)
        return {"id": sid, **kw}


def _make_orch(store, *, total_rounds=10, pre_goals=None, quick=False):
    from strategy_forge.engine.models import DeductionSession
    from strategy_forge.engine.orchestrator import DeductionOrchestrator

    orch = DeductionOrchestrator(
        session=DeductionSession(id="s1", total_rounds=total_rounds),
        graph=None, session_store=store,
        logger_fn=lambda p, m: None)
    if pre_goals is not None:
        orch._pre_goals = pre_goals
    orch._quick_mode = quick
    return orch


def test_adaptive_with_goals_uses_max_cap():
    """无显式轮数 + 有目标 → 100 轮上限，解析值回写会话行与 config。"""
    from strategy_forge.engine.orchestrator import _ADAPTIVE_MAX_ROUNDS
    store = _ConfigStore({"domain": "auto"})
    orch = _make_orch(store, total_rounds=10, pre_goals=["明确谁会掌权"])
    assert orch._resolve_total_rounds() == _ADAPTIVE_MAX_ROUNDS
    assert orch.session.total_rounds == _ADAPTIVE_MAX_ROUNDS
    assert any(u.get("total_rounds") == _ADAPTIVE_MAX_ROUNDS for u in store.updates)
    cfg_upd = [u for u in store.updates if "config_json" in u]
    assert cfg_upd and json.loads(cfg_upd[0]["config_json"])["total_rounds"] == _ADAPTIVE_MAX_ROUNDS


def test_adaptive_no_goals_fallback_cap():
    """无显式轮数 + 无目标（resume 旧会话/目标提交失败边缘）→ 兜底 20 轮。"""
    from strategy_forge.engine.orchestrator import _ADAPTIVE_NOGOAL_MAX
    store = _ConfigStore({"domain": "auto"})
    orch = _make_orch(store, total_rounds=10, pre_goals=[])
    assert orch._resolve_total_rounds() == _ADAPTIVE_NOGOAL_MAX


def test_explicit_total_rounds_respected():
    """显式指定（旧版前端/API/集成直传）优先于自适应。"""
    store = _ConfigStore({"total_rounds": 5})
    orch = _make_orch(store, total_rounds=5, pre_goals=["目标"])
    assert orch._resolve_total_rounds() == 5


def test_explicit_total_rounds_clamped():
    """显式巨值钳制 [1,100]（防御直写 store 的遗留数据）。"""
    from strategy_forge.engine.orchestrator import _ADAPTIVE_MAX_ROUNDS
    store = _ConfigStore({"total_rounds": 999})
    orch = _make_orch(store, total_rounds=999, pre_goals=["目标"])
    assert orch._resolve_total_rounds() == _ADAPTIVE_MAX_ROUNDS


def test_quick_mode_fallback_cap():
    """快速模式无显式轮数 → 封顶 5（run() 封顶已持久化，此处兜底）。"""
    from strategy_forge.engine.orchestrator import _QUICK_MAX_ROUNDS
    store = _ConfigStore({"quick_mode": True})
    orch = _make_orch(store, total_rounds=10, pre_goals=["目标"], quick=True)
    assert orch._resolve_total_rounds() == _QUICK_MAX_ROUNDS


def test_config_json_string_parsed():
    """config_json 为 JSON 字符串（DB 直读形态）同样正确解析。"""
    from strategy_forge.engine.orchestrator import _ADAPTIVE_MAX_ROUNDS
    store = _ConfigStore(json.dumps({"domain": "auto"}, ensure_ascii=False))
    orch = _make_orch(store, total_rounds=10, pre_goals=["目标"])
    assert orch._resolve_total_rounds() == _ADAPTIVE_MAX_ROUNDS


def test_resume_reads_persisted_cap_without_rewrite():
    """resume：config 已有首轮解析持久化的上限 → 直接沿用，无重复回写。"""
    from strategy_forge.engine.orchestrator import _ADAPTIVE_MAX_ROUNDS
    store = _ConfigStore({"total_rounds": _ADAPTIVE_MAX_ROUNDS})
    orch = _make_orch(store, total_rounds=_ADAPTIVE_MAX_ROUNDS, pre_goals=["目标"])
    assert orch._resolve_total_rounds() == _ADAPTIVE_MAX_ROUNDS
    assert not any("total_rounds" in u for u in store.updates)


# ── /start 目标必填守卫（API 级）──

@pytest.fixture
def env(monkeypatch, tmp_path):
    """临时数据目录 + 带引擎的测试 app（同 test_session_detail 隔离模式）。"""
    from strategy_forge.core.config import config
    monkeypatch.setattr(config, "deduction_data_dir", tmp_path / "data")

    from strategy_forge.engine.engine import DeductionEngine
    engine = DeductionEngine(tmp_path)
    app = FastAPI()
    app.include_router(forge_router)
    app.state.forge_engine = engine
    yield app, engine
    engine.close()


def test_start_rejected_without_goal(env):
    """无 pre-goal 会话启动被 400 拦截（无收敛信号，放行即烧满上限）。"""
    app, _engine = env
    with TestClient(app) as c:
        r = c.post("/api/forge/session", json={
            "title": "无目标会话", "source_material": "种子材料",
            "config": {"domain": "auto"},
        })
        assert r.status_code == 200
        sid = r.json()["id"]
        r2 = c.post(f"/api/forge/session/{sid}/start")
        assert r2.status_code == 400
        assert "推演目标为必填项" in r2.json()["detail"]


def test_start_allowed_with_goal(env, monkeypatch):
    """设定目标后守卫放行（stub 真实推演执行，只验守卫语义）。"""
    app, _engine = env
    monkeypatch.setattr(
        "strategy_forge.api.routes._run_deduction",
        lambda engine, session_id, cancel_event, cancels: _noop())
    with TestClient(app) as c:
        r = c.post("/api/forge/session", json={
            "title": "有目标会话", "source_material": "种子材料",
            "config": {"domain": "auto"},
        })
        sid = r.json()["id"]
        assert c.post(f"/api/forge/session/{sid}/pre-goal",
                      json={"content": "明确谁会掌权"}).status_code == 200
        r2 = c.post(f"/api/forge/session/{sid}/start")
        assert r2.status_code == 200
        assert r2.json()["status"] == "started"


async def _noop():
    return None
