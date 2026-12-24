"""P2 书籍 API 冒烟测试：/book* 端点接线 + 会话书籍引用 + 启动对账。

离线运行：ingest_book 被桩替换（不触 LLM/嵌入服务），验证的是
routes ↔ BookStore ↔ engine 的集成逻辑而非摄入本身。
"""
import time

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from strategy_forge.api.routes import reconcile_books
from strategy_forge.api.routes import router as forge_router


@pytest.fixture
def env(monkeypatch, tmp_path):
    """临时数据目录 + 桩摄入 + 带引擎的测试 app。"""
    from strategy_forge.core.config import config
    monkeypatch.setattr(config, "deduction_data_dir", tmp_path / "data")

    from strategy_forge.engine import book_ingest
    from strategy_forge.engine.engine import DeductionEngine

    async def _fake_ingest(*, book_dir, store, book_id, text, title="", **kw):
        # 桩：直接置 ready（真实摄入的断点/阶段逻辑见 test_book_asset.py）
        store.update(book_id, status="ready", stage="done")
        return {"cancelled": False}

    monkeypatch.setattr(book_ingest, "ingest_book", _fake_ingest)
    engine = DeductionEngine(tmp_path)
    app = FastAPI()
    app.include_router(forge_router)
    app.state.forge_engine = engine
    yield app, engine
    engine.close()


def _wait_ready(client, book_id, tries: int = 20):
    for _ in range(tries):
        rec = client.get(f"/api/forge/book/{book_id}").json()
        if rec.get("status") == "ready":
            return rec
        time.sleep(0.05)
    raise AssertionError(f"书籍未就绪: {rec}")


def test_book_lifecycle(env):
    app, engine = env
    with TestClient(app) as c:
        # 建书（JSON 文本）
        r = c.post("/api/forge/book", json={"title": "测试书", "text": "第一回 测试"})
        assert r.status_code == 200
        body = r.json()
        book_id = body["book_id"]
        assert len(book_id) == 16
        assert body["status"] == "ingesting"
        assert body["reused"] is False

        rec = _wait_ready(c, book_id)
        assert rec["status"] == "ready"
        assert rec["has_source"] is True
        assert rec["title"] == "测试书"

        # 列表
        books = c.get("/api/forge/books").json()
        assert any(b["book_id"] == book_id for b in books)

        # 重复提交同文本 → 幂等复用（同 book_id，不重复摄入）
        r2 = c.post("/api/forge/book", json={"title": "测试书", "text": "第一回 测试"})
        assert r2.json()["book_id"] == book_id
        assert r2.json()["reused"] is True

        # ready 状态重试 → 409
        assert c.post(f"/api/forge/book/{book_id}/retry").status_code == 409

        # 空文本 → 400
        assert c.post("/api/forge/book", json={"text": "  "}).status_code == 400

        # 删除
        assert c.delete(f"/api/forge/book/{book_id}").json() == {"deleted": book_id}
        assert c.get(f"/api/forge/book/{book_id}").status_code == 404
        assert c.delete(f"/api/forge/book/{book_id}").status_code == 404


def test_session_book_reference(env):
    app, engine = env
    with TestClient(app) as c:
        # 未就绪书籍 → 409（先造一条 pending 记录）
        engine.book_store.create("b-pending", "P", "h-pending")
        r = c.post("/api/forge/session",
                   json={"title": "s", "book_id": "b-pending"})
        assert r.status_code == 409

        # 不存在书籍 → 404
        assert c.post("/api/forge/session",
                      json={"title": "s", "book_id": "nope"}).status_code == 404

        # ready 书籍 → 会话带 book_id
        r = c.post("/api/forge/book", json={"title": "B", "text": "正文" * 10})
        book_id = r.json()["book_id"]
        _wait_ready(c, book_id)
        r = c.post("/api/forge/session",
                   json={"title": "水浒推演", "book_id": book_id})
        assert r.status_code == 200
        sid = r.json()["id"]
        assert r.json()["book_id"] == book_id
        detail = c.get(f"/api/forge/session/{sid}").json()
        assert detail["book_id"] == book_id

        # 运行中会话引用 → 删除被拒
        engine.session_store.update(sid, status="simulating")
        assert c.delete(f"/api/forge/book/{book_id}").status_code == 409
        # 会话终态 → 可删（物化副本不受影响）
        engine.session_store.update(sid, status="completed")
        assert c.delete(f"/api/forge/book/{book_id}").status_code == 200


def test_reconcile_books_marks_zombie_failed(env):
    app, engine = env
    engine.book_store.create("b-zombie", "Z", "h-zombie")
    engine.book_store.update("b-zombie", status="ingesting")
    fixed = reconcile_books(app)
    assert fixed == 1
    assert engine.book_store.get("b-zombie")["status"] == "failed"
    assert "重启" in engine.book_store.get("b-zombie")["error"]
    # ready 书籍不受对账影响
    engine.book_store.create("b-ok", "O", "h-ok")
    engine.book_store.update("b-ok", status="ready")
    assert reconcile_books(app) == 0
    assert engine.book_store.get("b-ok")["status"] == "ready"
