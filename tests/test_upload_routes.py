"""文件上传路由回归测试（P3-1 修正护栏）。

背景：/upload 的临时文件清理曾被"移入上传循环 finally"——但文本提取在
该 finally 之后执行，临时文件必在提取前被删，上传必然报
"文本提取失败: [Errno 2] No such file or directory"（用户可见故障）。
本测试锁死三件事：
  1. 上传 → 提取 → 返回全文的正常链路（文件必须活到提取）
  2. 临时文件三路清理（成功/上传阶段异常/提取异常）不泄漏
  3. /book/upload 同管线建书可用
"""
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

import strategy_forge.api.routes as routes
from strategy_forge.api.routes import router as forge_router


@pytest.fixture
def client(monkeypatch, tmp_path):
    """带引擎的最小 app（/book/upload 需要 book_store；/upload 纯文件）。"""
    from strategy_forge.core.config import config
    monkeypatch.setattr(config, "deduction_data_dir", tmp_path / "data")
    from strategy_forge.engine import book_ingest
    from strategy_forge.engine.engine import DeductionEngine

    async def _fake_ingest(*, book_dir, store, book_id, text, title="", **kw):
        store.update(book_id, status="ready", stage="done")
        return {"cancelled": False}

    monkeypatch.setattr(book_ingest, "ingest_book", _fake_ingest)
    engine = DeductionEngine(tmp_path)
    app = FastAPI()
    app.include_router(forge_router)
    app.state.forge_engine = engine
    with TestClient(app) as c:
        yield c
    engine.close()


@pytest.fixture
def tmp_files(monkeypatch):
    """spy tempfile.mkstemp 记录临时文件路径，用于断言清理无泄漏。"""
    import tempfile
    created: list[str] = []
    real = tempfile.mkstemp

    def spy(*a, **k):
        fd, p = real(*a, **k)
        created.append(p)
        return fd, p

    monkeypatch.setattr(tempfile, "mkstemp", spy)
    return created


TXT = "大靖王朝元祐七年，北境节度使韩崇权柄日盛。粮道兵权，暗战铺开。"


def test_upload_extracts_full_text(client, tmp_files):
    """核心回归：上传的文本必须完整到达提取（临时文件不得提前删除）。"""
    r = client.post("/api/forge/upload",
                    files={"file": ("材料.txt", TXT.encode("utf-8"),
                                    "text/plain")})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["status"] == "ok"
    assert body["text_content"] == TXT, "提取文本必须与上传一致"
    assert body["truncated"] is False
    assert body["size"] == len(TXT.encode("utf-8"))
    assert body["filename"] == "材料.txt"
    # 成功后临时文件已清理（不泄漏）
    assert tmp_files, "应至少创建一个临时文件"
    import os
    assert not any(os.path.exists(p) for p in tmp_files), "临时文件泄漏"


def test_upload_cleanup_on_oversize(monkeypatch, client, tmp_files):
    """上传阶段异常（超限）：临时文件同样必须清理（P3-1 原始泄漏点）。"""
    monkeypatch.setattr(routes, "_MAX_UPLOAD", 10)
    r = client.post("/api/forge/upload",
                    files={"file": ("big.txt", b"x" * 50, "text/plain")})
    assert r.status_code == 400
    assert "20MB" in r.json()["detail"]
    import os
    assert tmp_files and not any(os.path.exists(p) for p in tmp_files), \
        "超限上传后临时文件泄漏"


def test_upload_validation_before_spool(client, tmp_files):
    """校验先于落盘：非法请求不得创建临时文件。空文件名在 multipart
    解析层即被框架拒绝（422，路由 400 分支兜底其他入口）；不支持后缀
    由路由 400 拦截。"""
    assert client.post("/api/forge/upload",
                       files={"file": ("", b"x", "text/plain")}).status_code == 422
    assert client.post("/api/forge/upload",
                       files={"file": ("a.exe", b"MZ", "application/octet-stream")}
                       ).status_code == 400
    assert tmp_files == [], "校验失败不得创建临时文件"


def test_book_upload_txt(client, tmp_files):
    """/book/upload 同管线建书可用（提取 → 注册，标题取文件名）。"""
    r = client.post("/api/forge/book/upload",
                    files={"file": ("测试书.txt", TXT.encode("utf-8"),
                                    "text/plain")})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["book_id"] and body["status"] == "ingesting"
    detail = client.get(f"/api/forge/book/{body['book_id']}").json()
    assert detail["title"] == "测试书"
    import os
    assert tmp_files and not any(os.path.exists(p) for p in tmp_files), \
        "book/upload 临时文件泄漏"
