"""会话详情端点回归测试：GET /session/{id} 须携带种子材料与推演前目标。

前端切换会话时把详情载入创建表单——集成推演按钮以表单中的种子材料为
启用条件（选中历史会话即可对其发起集成推演）。旧版详情端点只回摘要
字段（无 source_material / pre_goals），选中会话后材料永远取不回，
集成推演按钮恒不可点。离线可跑（不触 LLM/嵌入服务）。
"""
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from strategy_forge.api.routes import router as forge_router


@pytest.fixture
def env(monkeypatch, tmp_path):
    """临时数据目录 + 带引擎的测试 app（同 test_book_api 的隔离模式）。"""
    from strategy_forge.core.config import config
    monkeypatch.setattr(config, "deduction_data_dir", tmp_path / "data")

    from strategy_forge.engine.engine import DeductionEngine
    engine = DeductionEngine(tmp_path)
    app = FastAPI()
    app.include_router(forge_router)
    app.state.forge_engine = engine
    yield app, engine
    engine.close()


def test_session_detail_carries_material_and_goals(env):
    """详情端点返回 source_material 与 pre_goals（集成推演按钮的数据源）。"""
    app, _engine = env
    with TestClient(app) as c:
        r = c.post("/api/forge/session", json={
            "title": "待推演材料", "source_material": "梁山泊材料正文",
            "config": {"domain": "auto", "total_rounds": 5},
        })
        assert r.status_code == 200
        sid = r.json()["id"]

        # 无目标会话：pre_goals 为空列表（非缺失键——前端直接消费）
        d0 = c.get(f"/api/forge/session/{sid}").json()
        assert d0["source_material"] == "梁山泊材料正文"
        assert d0["pre_goals"] == []

        # 模拟前端创建后串行提交目标（pre-goal 端点为追加语义）
        assert c.post(f"/api/forge/session/{sid}/pre-goal",
                      json={"content": "目标一"}).status_code == 200
        assert c.post(f"/api/forge/session/{sid}/pre-goal",
                      json={"content": "目标二"}).status_code == 200

        d = c.get(f"/api/forge/session/{sid}").json()
        assert d["pre_goals"] == ["目标一", "目标二"]
        # 原有摘要字段契约不受影响（向后兼容）
        assert d["id"] == sid
        assert d["title"] == "待推演材料"
        assert d["status"] == "created"
        assert d["total_rounds"] == 5


def test_session_detail_404_for_missing(env):
    """不存在会话 → 404（新增字段不改变错误路径）。"""
    app, _engine = env
    with TestClient(app) as c:
        assert c.get("/api/forge/session/nope").status_code == 404


def test_sessions_list_stays_lightweight(env):
    """列表端点不携带 source_material（材料可能很大，仅详情按需返回）。"""
    app, _engine = env
    with TestClient(app) as c:
        r = c.post("/api/forge/session", json={
            "title": "T", "source_material": "x" * 1000,
        })
        assert r.status_code == 200
        items = c.get("/api/forge/sessions").json()
        assert len(items) == 1
        assert "source_material" not in items[0]
