"""StrategyForge API routes — REST + SSE streaming.

All endpoints under /api/forge/.
"""
from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import re
import tempfile
from pathlib import Path
from typing import Any

from fastapi import APIRouter, File, HTTPException, Query, Request, UploadFile
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/forge", tags=["strategy-forge"])

_MAX_UPLOAD = 20 * 1024 * 1024
_ALLOWED_EXT = {
    ".txt", ".md", ".markdown", ".json", ".yaml", ".yml",
    ".py", ".js", ".ts", ".jsx", ".tsx", ".rs", ".go", ".java", ".c", ".cpp", ".h",
    ".pdf", ".docx", ".csv", ".log", ".rst", ".html", ".htm",
}


# 提取上限（字符）：内存防护，防止超大 PDF/DOCX 提取撑爆内存。这是推演
# 材料唯一的字数限制——注入侧不再截断：超长材料全文参与推演（更多分块，
# 更耗时/更多 token）。触顶时向上游显式报告 truncated 标志（静默截断会
# 让推演基于不完整材料进行且用户无从察觉）。
_EXTRACT_CAP = 1_000_000


def _extract_text_from_file(file_path: str, suffix: str) -> tuple[str, int]:
    """提取文本，返回 (文本, 原始字符数)。文本按 _EXTRACT_CAP 封顶。"""
    path = Path(file_path)
    text_exts = {
        ".txt", ".md", ".markdown", ".json", ".yaml", ".yml",
        ".py", ".js", ".ts", ".jsx", ".tsx", ".rs", ".go", ".java", ".c", ".cpp",
        ".h", ".csv", ".log", ".rst", ".html", ".htm",
    }
    if suffix in text_exts:
        try:
            raw = path.read_text(encoding="utf-8", errors="replace")
        except Exception:
            raw = path.read_text(encoding="gbk", errors="replace")
        return raw[:_EXTRACT_CAP], len(raw)
    if suffix == ".pdf":
        try:
            from PyPDF2 import PdfReader
            reader = PdfReader(file_path)
            raw = "\n".join(p.extract_text() or "" for p in reader.pages)
        except ImportError:
            raise HTTPException(501, "PDF 解析依赖 PyPDF2 缺失（请检查安装完整性）") from None
        return raw[:_EXTRACT_CAP], len(raw)
    if suffix == ".docx":
        try:
            from docx import Document
            doc = Document(file_path)
            raw = "\n".join(p.text for p in doc.paragraphs)
        except ImportError:
            raise HTTPException(501, "DOCX 解析依赖 python-docx 缺失（请检查安装完整性）") from None
        return raw[:_EXTRACT_CAP], len(raw)
    raise HTTPException(400, f"Unsupported file type: {suffix}")


# ── Request models ──

class CreateSessionRequest(BaseModel):
    title: str = Field(default="", description="会话标题")
    source_material: str = Field(default="", description="种子材料/原文")
    config: dict[str, Any] = Field(default_factory=dict)
    # 书籍模式（休眠 API，UI 无入口）：引用已摄入的书籍资产（图谱/向量/
    # intel 物化自书籍），source_material 可为空
    book_id: str = Field(default="", description="书籍资产 ID（可选）")


class InterventionRequest(BaseModel):
    content: str = Field(default="", description="用户干预内容")
    scope: str = Field(default="during", description="pre | during")
    round_number: int | None = Field(None, description="指定生效轮次")


class FsmOverrideRequest(BaseModel):
    agent: str = Field(..., description="目标智能体名称或实体ID")
    action_type: str = Field(..., description="强制执行的动作")
    # P3-5: intensity/rounds 入口钳制——旧版 intensity=999/rounds=10^9
    # 直通模拟器（intensity 参与 delta 计算致指标爆炸；巨轮数使 override
    # 事实永久生效，用户强制动作变成不可逆接管）
    intensity: float = Field(default=0.6, ge=0.0, le=1.0, description="动作强度 0-1")
    target: str = Field(default="", description="可选目标实体")
    rounds: int = Field(default=1, ge=1, le=100, description="强制生效的轮数")


class PreGoalRequest(BaseModel):
    content: str = Field(default="", description="推演前的愿景/目标")


# ── File upload ──

@router.post("/upload")
async def upload_source_file(file: UploadFile = File(...)):
    # 校验顺序：先空文件名再后缀（旧版先查后缀，空文件名后缀为 ""
    # 先命中"不支持的文件类型"分支，"文件名为空"提示不可达）
    filename = (file.filename or "").strip()
    if not filename:
        raise HTTPException(400, "文件名为空")
    suffix = Path(filename).suffix.lower()
    if suffix not in _ALLOWED_EXT:
        raise HTTPException(400, f"不支持的文件类型: {suffix}")
    fd, tmp_path = tempfile.mkstemp(suffix=suffix)
    try:
        try:
            total = 0
            while True:
                chunk = await file.read(1024 * 1024)
                if not chunk:
                    break
                total += len(chunk)
                if total > _MAX_UPLOAD:
                    raise HTTPException(400, "文件超过 20MB 限制")
                written = os.write(fd, chunk)
                if written != len(chunk):
                    raise HTTPException(500, "临时文件写入不完整（短写）")
        finally:
            os.close(fd)
        try:
            text, original_size = _extract_text_from_file(tmp_path, suffix)
        except HTTPException:
            raise
        except Exception as e:
            raise HTTPException(500, f"文本提取失败: {e}") from e
    finally:
        # P3-1（本轮修正）：临时文件清理必须覆盖上传与提取双阶段。旧版
        # "修复"把 unlink 移入上传循环的 finally——但提取在其后执行 →
        # 临时文件必在提取前被删，/upload 必然 ENOENT（用户可见报错
        # "文本提取失败: [Errno 2] No such file or directory"）。现上传
        # 异常（超 20MB/短写）/ 提取异常 / 成功三路均删除，无泄漏。
        with contextlib.suppress(OSError):
            os.unlink(tmp_path)
    # 不做注入截断：全文进入推演。仅当触及提取上限（_EXTRACT_CAP，内存
    # 防护）时显式上报——截断必须让用户可见
    return {
        "status": "ok", "filename": filename,
        "size": total, "text_content": text,
        "truncated": original_size > len(text), "original_size": original_size,
    }


# ── 书籍资产（P2: 长书摄入一次，会话轻量引用） ──

class BookCreateRequest(BaseModel):
    title: str = Field(default="", description="书名")
    text: str = Field(default="", description="全书文本")


def _book_state(app):
    """书籍摄入任务注册表（bid → Task）与取消事件（bid → Event）。"""
    if not hasattr(app.state, "book_tasks"):
        app.state.book_tasks = {}
    if not hasattr(app.state, "book_cancels"):
        app.state.book_cancels = {}
    return app.state.book_tasks, app.state.book_cancels


def _spawn_book_ingest(app, book_id: str) -> bool:
    """后台摄入任务统一入口（幂等：已在运行返回 False）。

    状态在任务创建前置为 ingesting（消除守卫→任务首行写状态之间的竞态
    窗口，同 /optimize 的 P2-5 修复语义）。
    """
    from strategy_forge.engine.book_ingest import ingest_book

    tasks, cancels = _book_state(app)
    existing = tasks.get(book_id)
    if existing is not None and not existing.done():
        return False
    engine = _get_engine_from_app(app)
    store = engine.book_store
    rec = store.get(book_id)
    if rec is None or rec.get("status") not in ("pending", "failed"):
        return False
    source_path = engine.book_dir(book_id) / "source.txt"
    if not source_path.exists():
        raise HTTPException(404, f"书籍原文缺失: {book_id}")
    text = source_path.read_text(encoding="utf-8")

    ev = asyncio.Event()
    cancels[book_id] = ev
    store.update(book_id, status="ingesting", error="")

    def _log(phase: str, msg: str) -> None:
        logger.info("[Book %s] %s: %s", book_id, phase, msg)

    def _progress(info: dict) -> None:
        with contextlib.suppress(Exception):
            store.update(book_id,
                         progress_json=json.dumps(info, ensure_ascii=False))

    async def _task():
        try:
            await ingest_book(
                book_dir=engine.book_dir(book_id), store=store,
                book_id=book_id, text=text, title=rec.get("title", ""),
                log_fn=_log, progress_cb=_progress, cancel_event=ev)
        except Exception:
            # ingest_book 内部已置 failed + error；此处仅兜底日志
            logger.exception("[Book] 摄入任务异常退出")
        finally:
            if cancels.get(book_id) is ev:
                cancels.pop(book_id, None)

    task = _spawn_bg_task(app, _task())
    tasks[book_id] = task
    return True


def _register_book(app, *, title: str, text: str) -> dict[str, Any]:
    """注册书籍（内容哈希寻址幂等）+ 落盘原文 + 启动后台摄入。"""
    from strategy_forge.engine.book_ingest import content_hash, make_book_id

    engine = _get_engine_from_app(app)
    store = engine.book_store
    book_id = make_book_id(text)
    existing = store.get(book_id)
    if existing is not None:
        status = existing.get("status")
        if status == "ready":
            return {"book_id": book_id, "status": "ready", "reused": True}
        if status == "ingesting":
            return {"book_id": book_id, "status": "ingesting", "reused": True}
        # pending/failed：复用记录，落盘原文后续传
        title = title or existing.get("title", "")
    else:
        store.create(book_id, title, content_hash(text), source_chars=len(text))
    # 原文落盘（摄入任务从磁盘读取；端点内同步写避免任务竞读）
    book_dir = engine.book_dir(book_id)
    book_dir.mkdir(parents=True, exist_ok=True)
    src_path = book_dir / "source.txt"
    if not src_path.exists():
        src_path.write_text(text, encoding="utf-8")
    _spawn_book_ingest(app, book_id)
    return {"book_id": book_id, "status": "ingesting",
            "reused": existing is not None}


@router.post("/book")
async def create_book(req: BookCreateRequest, request: Request):
    """JSON 文本建书：内容哈希寻址，重复上传同书幂等复用。"""
    if not (req.text or "").strip():
        raise HTTPException(400, "书籍文本为空")
    if len(req.text) > _EXTRACT_CAP:
        raise HTTPException(400, f"书籍文本超过 {_EXTRACT_CAP} 字上限")
    return _register_book(request.app, title=(req.title or "").strip(),
                          text=req.text)


@router.post("/book/upload")
async def upload_book(file: UploadFile = File(...), request: Request = None):
    """文件建书：同 /upload 的提取管线（受 20MB 文件与 1M 字提取上限约束）。"""
    filename = (file.filename or "").strip()
    if not filename:
        raise HTTPException(400, "文件名为空")
    suffix = Path(filename).suffix.lower()
    if suffix not in _ALLOWED_EXT:
        raise HTTPException(400, f"不支持的文件类型: {suffix}")
    fd, tmp_path = tempfile.mkstemp(suffix=suffix)
    try:
        try:
            total = 0
            while True:
                chunk = await file.read(1024 * 1024)
                if not chunk:
                    break
                total += len(chunk)
                if total > _MAX_UPLOAD:
                    raise HTTPException(400, "文件超过 20MB 限制")
                written = os.write(fd, chunk)
                if written != len(chunk):
                    raise HTTPException(500, "临时文件写入不完整（短写）")
        finally:
            os.close(fd)
        try:
            full_text, _orig = _extract_text_from_file(tmp_path, suffix)
        except HTTPException:
            raise
        except Exception as e:
            raise HTTPException(500, f"文本提取失败: {e}") from e
    finally:
        # 与 /upload 同构：清理覆盖上传+提取双阶段（兼堵 P3-1 原始泄漏——
        # 旧版 unlink 只在提取 finally，上传阶段抛异常时临时文件泄漏）
        with contextlib.suppress(OSError):
            os.unlink(tmp_path)
    if not full_text.strip():
        raise HTTPException(400, "文件未提取到文本内容")
    title = Path(filename).stem
    return _register_book(request.app, title=title, text=full_text)


@router.get("/books")
async def list_books(limit: int = Query(100, ge=1, le=500), request: Request = None):
    engine = _get_engine(request)
    return engine.book_store.list_all(limit=limit)


@router.get("/book/{book_id}")
async def get_book(book_id: str, request: Request):
    """书籍详情：状态/进度/统计 + 章节索引。"""
    engine = _get_engine(request)
    rec = engine.book_store.get(book_id)
    if rec is None:
        raise HTTPException(404, "Book not found")
    from strategy_forge.engine.book_ingest import load_book_meta
    meta = load_book_meta(engine.book_dir(book_id)) or {}
    chapters = meta.get("chapters") or []
    return {
        **rec,
        "chapter_count": len(chapters),
        "chapters": chapters,
        "has_source": (engine.book_dir(book_id) / "source.txt").exists(),
    }


@router.post("/book/{book_id}/retry")
async def retry_book(book_id: str, request: Request):
    """重试/续传摄入（pending/failed 状态；断点从 meta+检查点恢复）。"""
    engine = _get_engine(request)
    rec = engine.book_store.get(book_id)
    if rec is None:
        raise HTTPException(404, "Book not found")
    if rec.get("status") == "ready":
        raise HTTPException(409, "书籍已就绪，无需重试")
    if not _spawn_book_ingest(request.app, book_id):
        raise HTTPException(409, "该书籍的摄入任务正在运行中")
    return {"book_id": book_id, "status": "ingesting"}


@router.post("/book/{book_id}/cancel")
async def cancel_book(book_id: str, request: Request):
    """取消摄入（进度已持久化，可重试断点续传）。"""
    _, cancels = _book_state(request.app)
    ev = cancels.get(book_id)
    if ev is not None:
        ev.set()
        return {"cancelled": True}
    return {"cancelled": False}


@router.delete("/book/{book_id}")
async def delete_book(book_id: str, request: Request):
    """删除书籍资产：取消运行中任务 → 删向量表 → 删目录 → 删注册行。

    已物化的会话不受影响（图谱/溯源是复制品）；后续新会话引用将被拒绝。
    """
    engine = _get_engine(request)
    rec = engine.book_store.get(book_id)
    if rec is None:
        raise HTTPException(404, "Book not found")
    tasks, cancels = _book_state(request.app)
    task = tasks.get(book_id)
    if task is not None and not task.done():
        raise HTTPException(409, "该书籍正在摄入中，请先取消再删除")
    # 有运行中会话引用时拒绝（物化中的会话依赖书籍目录）
    try:
        for s in engine.session_store.list_all(limit=500):
            if s.get("book_id") == book_id and s.get("status") in _RUNNING_STATUSES:
                raise HTTPException(
                    409, f"会话 {s.get('id')} 正在使用该书籍（状态 "
                         f"{s.get('status')}），无法删除")
    except HTTPException:
        raise
    except Exception:
        logger.warning("[Book] 引用会话检查失败（继续删除）", exc_info=True)
    ev = cancels.get(book_id)
    if ev is not None:
        ev.set()
    # 清理共享向量库的书籍 chunk 表
    try:
        from strategy_forge.core.config import config as _cfg
        from strategy_forge.engine.preprocessor import DeductionPreprocessor
        pp = DeductionPreprocessor(_cfg.project_root, "_book_cleanup")
        pp.drop_table(f"book_chunks_{book_id}")
        pp.close()
    except Exception as e:
        logger.warning("[Book] 向量表清理失败（不影响删除）: %s", e)
    import shutil
    shutil.rmtree(engine.book_dir(book_id), ignore_errors=True)
    engine.book_store.delete(book_id)
    return {"deleted": book_id}


def reconcile_books(app) -> int:
    """启动时对账僵尸书籍：ingesting → failed（可重试断点续传）。

    同 reconcile_zombie_sessions：进程崩溃/重启后内存任务消失，但注册表
    状态停留在 ingesting——前端永远显示"摄入中"且 retry 被运行守卫拦截。
    """
    engine = _get_engine_from_app(app)
    fixed = 0
    try:
        books = engine.book_store.list_all(limit=500)
    except Exception:
        logger.exception("[StrategyForge] 启动对账：读取书籍列表失败")
        return 0
    for b in books:
        if (b.get("status") or "") == "ingesting":
            try:
                engine.book_store.update(
                    b["book_id"], status="failed",
                    error="书籍摄入因后端进程重启而中断（点击重试可断点续传）")
                fixed += 1
            except Exception:
                logger.exception("[StrategyForge] 启动对账：书籍 %s 处理失败",
                                 b.get("book_id"))
    if fixed:
        logger.warning("[StrategyForge] 启动对账：%d 本僵尸书籍已置为 failed", fixed)
    return fixed


# ── Session CRUD ──

@router.post("/session")
async def create_session(req: CreateSessionRequest, request: Request):
    engine = _get_engine(request)
    # P2: 书籍模式校验——书籍必须存在且摄入完成（ready）才能引用
    book_id = (req.book_id or "").strip()
    if book_id:
        rec = engine.book_store.get(book_id)
        if rec is None:
            raise HTTPException(404, f"书籍不存在: {book_id}")
        if rec.get("status") != "ready":
            raise HTTPException(409, f"书籍尚未就绪（当前状态: {rec.get('status')}），"
                                     "请等待摄入完成或重试摄入")
    session = engine.create_session(req.title, req.source_material, req.config,
                                    book_id=book_id)
    return {
        "id": session.id, "title": session.title, "book_id": session.book_id,
        "status": session.status.value, "created_at": session.created_at,
    }


@router.get("/session/{session_id}")
async def get_session(session_id: str, request: Request):
    engine = _get_engine(request)
    session = engine.get_session(session_id)
    if session is None:
        raise HTTPException(404, "Session not found")
    # 修复：详情端点补充种子材料与推演前目标——前端切换会话时把它们载入
    # 创建表单，集成推演按钮依赖表单中的种子材料（旧版只回摘要字段，
    # 选中历史会话后集成推演永远不可点）。/sessions 列表不含这两项
    # （列表保持轻量），仅本端点按需返回。
    row = engine.session_store.get(session_id) or {}
    cfg = row.get("config_json") or {}
    return {
        "id": session.id, "title": session.title, "book_id": session.book_id,
        "status": session.status.value, "phase": session.phase.value,
        "entity_count": session.entity_count, "relation_count": session.relation_count,
        "agent_count": session.agent_count, "current_round": session.current_round,
        "total_rounds": session.total_rounds,
        "created_at": session.created_at, "error": session.error,
        "source_material": session.source_material,
        "pre_goals": list(cfg.get("pre_goals") or []),
    }


@router.get("/sessions")
async def list_sessions(limit: int = Query(50, ge=1, le=200), request: Request = None):
    engine = _get_engine(request)
    return engine.list_sessions(limit=limit)


@router.delete("/session/{session_id}")
async def delete_session(session_id: str, request: Request):
    engine = _get_engine(request)
    try:
        engine.delete_session(session_id)
    except ValueError as e:
        raise HTTPException(409, str(e)) from e
    # Cleanup accumulator to free memory
    from strategy_forge.core.token_counter import accumulator
    accumulator.remove_session(session_id)
    # P2 修复：同步清理干预预处理器缓存（持向量库连接，防无界累积）
    _pp_cache(request.app).pop(session_id, None)
    # P3-4: 同步清理流事件/轮次数据/快照/FSM override 表——旧版只在
    # engine.start 的 finally 清理，删除从未启动的会话（或强删运行中
    # 会话而任务尚未收尾）时这些 dict 条目残留累积
    engine.cleanup_events(session_id)
    return {"deleted": session_id}


@router.delete("/session/{session_id}/force")
async def force_delete_session(session_id: str, request: Request):
    engine = _get_engine(request)
    # 修复（第二轮审计 P2-15）：force 删除旧版不停运行中任务——任务在
    # 会话行/Kuzu 目录/向量表被删后继续运行（孤儿日志 INSERT、LLM
    # token 继续燃烧、对已删目录操作报错），也不清理 token accumulator。
    # 先置两套取消事件（主推演 + 优化器），再删除。
    cancels, _ = _ded_state(request.app)
    ev = cancels.get(session_id)
    if ev is not None:
        ev.set()
    _, opt_cancels, _ = _opt_state(request.app)
    opt_ev = opt_cancels.get(session_id)
    if opt_ev is not None:
        opt_ev.set()
    engine.delete_session(session_id, force=True)
    from strategy_forge.core.token_counter import accumulator
    accumulator.remove_session(session_id)
    # P2 修复：同步清理干预预处理器缓存（同普通删除端点）
    _pp_cache(request.app).pop(session_id, None)
    # P3-4: 同普通删除端点——清理流事件/轮次数据/快照/FSM override 表
    engine.cleanup_events(session_id)
    return {"deleted": session_id}


# ── Pipeline control ──

def _pp_cache(app):
    """会话干预预处理器缓存（sid → DeductionPreprocessor）。

    P2 修复：集中 dict 管理（替代旧版 app.state 上的 _pp_{sid} 动态属性，
    后者无法枚举、会话删除时无法清理）——删除端点同步 pop。"""
    if not hasattr(app.state, "pp_cache"):
        app.state.pp_cache = {}
    return app.state.pp_cache


def _ded_state(app):
    """主推演任务的取消事件与任务句柄注册表（sid → Event / Task）。

    修复（第二轮审计 P1-1）：旧版守卫只看 cancel Event 的 is_set()——
    暂停 set() 后、任务尚未退出的窗口内，新 /start 可通过守卫造成双
    orchestrator 并发；且旧任务 finally 无条件 pop 会窃取新任务的
    Event，使其永远无法取消。现以 Task 存活状态为准。"""
    if not hasattr(app.state, "ded_cancels"):
        app.state.ded_cancels = {}
    if not hasattr(app.state, "ded_tasks"):
        app.state.ded_tasks = {}
    return app.state.ded_cancels, app.state.ded_tasks


def _spawn_bg_task(app, coro):
    """后台任务统一入口：持有强引用。

    事件循环仅弱引用任务（官方文档明示的 GC 风险模式）——旧版
    `asyncio.create_task(...)` 返回值被丢弃，任务可能在完成前被回收。"""
    tasks = getattr(app.state, "bg_tasks", None)
    if tasks is None:
        tasks = set()
        app.state.bg_tasks = tasks
    t = asyncio.create_task(coro)
    tasks.add(t)
    t.add_done_callback(tasks.discard)
    return t


@router.post("/session/{session_id}/start")
async def start_deduction(session_id: str, request: Request):
    engine = _get_engine(request)
    session = engine.get_session(session_id)
    if session is None:
        raise HTTPException(404, "Session not found")
    # 修复（P1-6/P2-6）：已处于运行态（含 optimizing）直接拒绝——
    # 旧版放行后 engine.start 对 SIMULATING/REPORTING 静默早退，却仍返回
    # "started" 骗前端；也不拦"优化器运行中并发主推演"（两者并发竞写
    # Kuzu/sqlite-vec/SQLite）。僵尸会话由启动对账（lifespan）置 failed 后可重跑。
    if session.status.value in _RUNNING_STATUSES:
        raise HTTPException(409, f"无法启动：当前状态为 {session.status.value}"
                                 "（若为崩溃残留，请强制删除会话后重建）")
    # 推演目标必填：无 pre-goal 的会话没有收敛信号（收敛检查依赖目标锚点），
    # 放行后只能跑满自适应上限而无明确终点——入口拦截，提示先设定目标。
    # （仅拦新启动/重新推演；/resume 续跑不拦——旧规则启动的无目标会话
    # 暂停后仍可继续，编排器对无目标会话有兜底轮数上限）
    _sdata = engine.session_store.get(session_id) or {}
    _scfg = (_sdata or {}).get("config_json", {}) or {}
    if isinstance(_scfg, str):
        try:
            _scfg = json.loads(_scfg)
        except Exception:
            _scfg = {}
    if not (isinstance(_scfg, dict) and _scfg.get("pre_goals")):
        raise HTTPException(400, "推演目标为必填项：请先为该会话设定推演前目标，"
                                 "再启动推演。")
    cancels, ded_tasks = _ded_state(request.app)
    existing = ded_tasks.get(session_id)
    if existing is not None and not existing.done():
        raise HTTPException(409, "该会话的推演任务正在运行中")
    cancel_event = asyncio.Event()
    cancels[session_id] = cancel_event
    try:
        # 后台异步执行推演，立即返回——前端通过轮询状态感知"推演中"并显示取消按钮
        task = _spawn_bg_task(request.app,
                              _run_deduction(engine, session_id, cancel_event, cancels))
        ded_tasks[session_id] = task
        return {"session_id": session_id, "status": "started"}
    except Exception as e:
        logger.exception("[StrategyForge] start failed")
        if cancels.get(session_id) is cancel_event:
            cancels.pop(session_id, None)
        raise HTTPException(500, str(e)) from e


async def _run_deduction(engine, session_id: str, cancel_event, cancels: dict):
    try:
        await engine.start(session_id, cancel_event=cancel_event)
    except Exception as e:
        logger.exception("[StrategyForge] background deduction failed")
        # P2-3 修复：兜底落库——engine.start 正常路径内部已吞异常
        # （orchestrator 置 FAILED+error），但异常处理器自身抛错（DB 写
        # 失败）或 engine.start 外层抛错（开图失败/收尾持久化失败）时，
        # 会话停留在运行态：start 守卫拒绝再启动、用户看不到任何错误。
        # 这里对仍处运行态的会话兜底置 failed+error（不覆盖 failed/
        # paused/complete 等已有准确信息的状态），并写日志留痕。
        try:
            row = engine.session_store.get(session_id) or {}
            if str(row.get("status", "")) in _RUNNING_STATUSES:
                engine.session_store.update(session_id, status="failed",
                                            error=str(e)[:500])
            engine.log(session_id, "orchestrator", f"推演异常终止: {e}")
        except Exception:
            logger.exception("[StrategyForge] 会话 %s 兜底状态落库失败",
                             session_id)
    finally:
        # 只清理自己的事件：暂停 set() 后任务收尾期间，新任务可能已
        # 注册新 Event，无条件 pop 会把它偷走（新任务从此无法取消）
        if cancels.get(session_id) is cancel_event:
            cancels.pop(session_id, None)


@router.post("/session/{session_id}/start/cancel")
async def cancel_deduction(session_id: str, request: Request):
    cancels, _ = _ded_state(request.app)
    ev = cancels.get(session_id)
    if ev is not None:
        ev.set()
        return {"cancelled": True}
    return {"cancelled": False}


# ── 集成推演（Ensemble：同材料 N 次独立推演 + 共识/分布聚合） ──

class EnsembleRequest(BaseModel):
    title: str = Field(default="", description="集成任务标题前缀")
    source_material: str = Field(default="", description="种子材料/原文")
    config: dict[str, Any] = Field(default_factory=dict)
    n_runs: int = Field(default=3, ge=2, le=10, description="独立推演次数 (2-10)")


def _ens_state(app):
    """集成任务注册表（eid → job dict）与取消事件（eid → Event）。"""
    if not hasattr(app.state, "ens_jobs"):
        app.state.ens_jobs = {}
    if not hasattr(app.state, "ens_cancels"):
        app.state.ens_cancels = {}
    return app.state.ens_jobs, app.state.ens_cancels


@router.post("/ensemble")
async def create_ensemble(req: EnsembleRequest, request: Request):
    """同一种子材料跑 N 次独立推演，聚合共识与分布（P1）。

    对冲单次推演的非确定性（会话 RNG 种子 + LLM 采样）：聚合基于各次
    运行的客观裁决，只统计成功产出报告的运行。任务后台顺序执行（避免
    并发写共享存储），经 GET /ensemble/{id} 轮询进度与结果。
    """
    engine = _get_engine(request)
    if not (req.source_material or "").strip():
        raise HTTPException(400, "种子材料为空")
    import uuid

    from strategy_forge.engine.ensemble import run_ensemble, save_ensemble_result
    eid = uuid.uuid4().hex[:12]
    jobs, cancels = _ens_state(request.app)
    job: dict[str, Any] = {"id": eid, "status": "running", "n_runs": req.n_runs,
                           "progress": {}, "result": None, "error": None}
    jobs[eid] = job
    cancel_event = asyncio.Event()
    cancels[eid] = cancel_event

    def _log(phase: str, msg: str):
        logger.info("[Ensemble %s] %s: %s", eid, phase, msg)

    async def _task():
        try:
            result = await run_ensemble(
                engine, req.source_material,
                title_prefix=(req.title or "").strip() or "ensemble",
                config=req.config, n_runs=req.n_runs,
                cancel_event=cancel_event, log_fn=_log,
                progress=job["progress"])
            job["result"] = result
            job["status"] = "cancelled" if result.get("cancelled") else "complete"
            try:
                save_ensemble_result(engine.data_dir, eid, result)
            except Exception as e:
                logger.warning("[Ensemble] 结果落盘失败（不影响本次返回）: %s", e)
        except Exception as e:
            logger.exception("[Ensemble] 任务失败")
            job["status"] = "failed"
            job["error"] = str(e)[:500]
        finally:
            if cancels.get(eid) is cancel_event:
                cancels.pop(eid, None)

    _spawn_bg_task(request.app, _task())
    return {"ensemble_id": eid, "status": "running", "n_runs": req.n_runs}


@router.get("/ensemble/{ensemble_id}")
async def get_ensemble(ensemble_id: str, request: Request):
    jobs, _ = _ens_state(request.app)
    job = jobs.get(ensemble_id)
    if job is not None:
        return job
    # 重启后恢复：从落盘结果读取（任务注册表是内存态）
    engine = _get_engine(request)
    from strategy_forge.engine.ensemble import load_ensemble_result
    saved = load_ensemble_result(engine.data_dir, ensemble_id)
    if saved is not None:
        # P3-3: 恢复状态按落盘结果的 cancelled 标志——旧版一律 "complete"，
        # 被取消的任务在后端重启后显示为正常完成（与内存注册表的
        # :650 口径 "cancelled" if result.get("cancelled") 不一致）
        return {"id": ensemble_id,
                "status": "cancelled" if saved.get("cancelled") else "complete",
                "progress": {}, "result": saved, "error": None}
    raise HTTPException(404, "Ensemble task not found")


@router.post("/ensemble/{ensemble_id}/cancel")
async def cancel_ensemble(ensemble_id: str, request: Request):
    _, cancels = _ens_state(request.app)
    ev = cancels.get(ensemble_id)
    if ev is not None:
        ev.set()
        return {"cancelled": True}
    return {"cancelled": False}


@router.post("/session/{session_id}/pause")
async def pause_deduction(session_id: str, request: Request):
    """暂停推演：保存当前进度到快照，状态变为 paused。"""
    engine = _get_engine(request)
    session = engine.get_session(session_id)
    if session is None:
        raise HTTPException(404, "Session not found")
    if session.status.value not in _RUNNING_STATUSES:
        raise HTTPException(409, f"无法暂停：当前状态为 {session.status.value}")
    cancels, ded_tasks = _ded_state(request.app)
    task = ded_tasks.get(session_id)
    ev = cancels.get(session_id)
    if ev is not None and (task is None or not task.done()):
        ev.set()
        engine.log(session_id, "control", "用户暂停推演")
        return {"session_id": session_id, "status": "pausing"}
    # 优化器任务也响应暂停（旧版只查主推演注册表——优化期间点"停止
    # 推演"静默 no-op 返回 200，用户无从停止优化任务）
    opt_tasks, opt_cancels, _ = _opt_state(request.app)
    opt_task = opt_tasks.get(session_id)
    if opt_task is not None and not opt_task.done():
        opt_ev = opt_cancels.get(session_id)
        if opt_ev is not None:
            opt_ev.set()
        engine.log(session_id, "control", "用户暂停优化任务")
        return {"session_id": session_id, "status": "pausing", "target": "optimize"}
    raise HTTPException(409, "没有正在运行的推演/优化任务（状态可能已变化，请刷新后重试）")


@router.post("/session/{session_id}/resume")
async def resume_deduction(session_id: str, request: Request):
    """继续推演：从 paused/failed 断点恢复。"""
    # 延迟导入：避免 routes 模块加载即拉起整个引擎依赖链（与 _get_engine 一致）
    from strategy_forge.engine.models import SessionStatus
    engine = _get_engine(request)
    session = engine.get_session(session_id)
    if session is None:
        raise HTTPException(404, "Session not found")
    # 修复（第二轮审计）：failed 会话也允许恢复——异常路径已保存进度快照
    # （见 orchestrator.run 的失败处理器），用户修复 LLM 后可断点续推，
    # 无需从头重跑。complete 会话仍走 /start（重新推演语义）。
    if session.status not in (SessionStatus.PAUSED, SessionStatus.FAILED):
        raise HTTPException(409, f"无法继续：当前状态为 {session.status.value}")
    # 修复（P1-A1/P2-6）：
    # 1) SessionStatus 此前全文件未导入 → 任何 resume 请求必 NameError 500；
    # 2) 补与 /start 相同的运行中守卫：两个快速 resume 请求在任务改状态前
    #    都可通过单点检查 → 双 orchestrator 并发写同一会话/Kuzu，且第一个
    #    的 cancel Event 被覆盖后再也无法取消。
    # 第二轮审计：守卫改以 Task 存活为准（Event.is_set 在暂停收尾窗口
    # 为 True，会被绕过）。
    cancels, ded_tasks = _ded_state(request.app)
    existing = ded_tasks.get(session_id)
    if existing is not None and not existing.done():
        raise HTTPException(409, "该会话的推演任务正在运行中")
    engine.log(session_id, "control", "用户继续推演")
    cancel_event = asyncio.Event()
    cancels[session_id] = cancel_event
    task = _spawn_bg_task(request.app,
                          _run_deduction(engine, session_id, cancel_event, cancels))
    ded_tasks[session_id] = task
    return {"session_id": session_id, "status": "resuming"}


# ── 策略优化器 (蒙特卡洛多方案对比) ──

class OptimizeRequest(BaseModel):
    scenarios: list[dict] = Field(default_factory=list)
    win_condition: str = ""
    iterations: int = 20
    objective: str = "balanced"
    max_concurrent: int | None = None


class SettingsRequest(BaseModel):
    enable_multi_action: bool = False
    max_actions: int = 3
    weather: str = ""
    terrain: str = ""


def _opt_state(app):
    if not hasattr(app.state, "optimize_tasks"):
        app.state.optimize_tasks = {}
    if not hasattr(app.state, "optimize_cancel"):
        app.state.optimize_cancel = {}
    if not hasattr(app.state, "optimize_progress"):
        app.state.optimize_progress = {}
    return app.state.optimize_tasks, app.state.optimize_cancel, app.state.optimize_progress


@router.post("/session/{session_id}/optimize")
async def run_optimization(session_id: str, body: OptimizeRequest, request: Request):
    engine = _get_engine(request)
    session = engine.get_session(session_id)
    if session is None:
        raise HTTPException(404, "Session not found")

    tasks, cancels, progress = _opt_state(request.app)
    existing = tasks.get(session_id)
    if existing is not None and not existing.done():
        raise HTTPException(409, "该会话的优化任务正在运行中")
    # 修复（第二轮审计 P2-5）：守卫状态集弱于 /start（ontology_running 等
    # 不拦、paused 不拦——对 paused 会话启动优化会把它推进到 complete，
    # 丢失暂停恢复点）。统一用 _RUNNING_STATUSES 全集并显式拒绝 paused。
    if session.status.value in _RUNNING_STATUSES:
        raise HTTPException(409, "推演/优化进行中，请等待完成")
    if session.status.value == "paused":
        raise HTTPException(409, "会话处于暂停状态：请先继续或放弃推演，再启动优化")

    # 方案校验（至少 1 个；允许无指令的默认基线策略）
    scenarios: list[dict] = []
    for idx, s in enumerate(body.scenarios or []):
        directive = str(s.get("directive", "")).strip()
        name = str(s.get("name", "")).strip() or f"方案 {idx + 1}"
        scenarios.append({"name": name, "directive": directive,
                          "win_target": s.get("win_target")})
    if not scenarios:
        scenarios = [{"name": "默认策略", "directive": ""}]

    # 胜利条件回退：请求 > 会话 pre_goals > 报错
    win_condition = (body.win_condition or "").strip()
    if not win_condition:
        data = engine.session_store.get(session_id)
        cfg = (data or {}).get("config_json", {}) or {}
        if isinstance(cfg, str):
            cfg = json.loads(cfg)
        pre_goals = cfg.get("pre_goals", [])
        if pre_goals:
            win_condition = "；".join(str(g) for g in pre_goals)
        else:
            raise HTTPException(
                400,
                "未指定胜利条件(win_condition)。请在优化器面板填写胜利条件，"
                "或先为该会话设定推演前目标(pre-goal)。",
            )

    iterations = max(1, min(int(body.iterations or 20), 200))
    # P3-5: max_concurrent 钳制 [1,16]——过大值制造海量并发 LLM 连接压垮
    # 本地推理服务（Strata/LM Studio 单实例），非正值破坏优化器并发语义
    if body.max_concurrent is not None:
        body = body.model_copy(update={
            "max_concurrent": max(1, min(int(body.max_concurrent), 16))})

    # 多动作设置以会话 config_json 为单一真值源（由 /settings 写入），优化器与主推演统一读取

    from strategy_forge.engine.optimizer import StrategyOptimizer
    optimizer = StrategyOptimizer(engine)
    cancel_event = asyncio.Event()
    cancels[session_id] = cancel_event
    progress[session_id] = {"done": 0, "total": len(scenarios) * iterations,
                            "current": "", "best_win": 0.0}

    def progress_cb(done, total, current, outcome):
        prev = progress.get(session_id, {})
        progress[session_id] = {
            "done": done, "total": total, "current": current,
            "best_win": max(prev.get("best_win", 0.0), outcome.win_score),
        }

    async def _task():
        try:
            report = await optimizer.run_monte_carlo(
                session_id=session_id, scenarios=scenarios, win_condition=win_condition,
                iterations=iterations, objective=body.objective,
                max_concurrent=body.max_concurrent, cancel_event=cancel_event,
                progress_cb=progress_cb,
            )
            if cancel_event.is_set() or report.get("cancelled"):
                # P2-1 修复：用户取消不得标记 complete——此时报告为部分
                # 结果（优化器已置 cancelled 标志），口径对照 ensemble
                # 先例（job["status"] = "cancelled" if ...）；保留部分
                # 结果供前端展示（optReport.cancelled 分支）
                engine.session_store.update(
                    session_id,
                    optimization_report_json=json.dumps(report, ensure_ascii=False),
                    status="cancelled",
                    error="优化已被用户取消（保留部分结果）",
                )
                engine.log(session_id, "optimize", "优化已取消（保留部分结果）")
            else:
                engine.session_store.update(
                    session_id,
                    optimization_report_json=json.dumps(report, ensure_ascii=False),
                    status="complete",
                )
        except Exception as e:
            logger.exception("[StrategyForge] optimize failed")
            engine.session_store.update(session_id, status="failed", error=str(e)[:500])
            engine.log(session_id, "optimize", f"优化失败：{e}")
        finally:
            # 只清理自己的事件（同 _run_deduction：避免窃取新任务的 Event）
            if cancels.get(session_id) is cancel_event:
                cancels.pop(session_id, None)

    # 修复（P2-5）：状态在守卫通过后、任务创建前置为 optimizing，消除
    # "守卫检查 → 任务首行才写状态"之间的竞态窗口（并发 /start 会看到旧
    # 状态而放行，导致主推演与优化器并发写同一会话）。
    engine.session_store.update(session_id, status="optimizing")
    tasks[session_id] = asyncio.create_task(_task())
    return {"status": "started", "total_runs": len(scenarios) * iterations}


@router.post("/session/{session_id}/optimize/cancel")
async def cancel_optimization(session_id: str, request: Request):
    _, cancels, _ = _opt_state(request.app)
    ev = cancels.get(session_id)
    if ev is not None:
        ev.set()
        return {"cancelled": True}
    return {"cancelled": False}


@router.get("/session/{session_id}/optimize/result")
async def optimization_result(session_id: str, request: Request):
    engine = _get_engine(request)
    tasks, _, progress = _opt_state(request.app)
    task = tasks.get(session_id)
    running = task is not None and not task.done()
    data = engine.session_store.get(session_id)
    if data is None:
        raise HTTPException(404, "Session not found")
    report = data.get("optimization_report_json", {}) or {}
    if isinstance(report, str):
        report = json.loads(report or "{}")
    return {
        "running": running,
        "status": data.get("status", ""),
        "progress": progress.get(session_id, {}),
        "report": report,
    }


@router.post("/session/{session_id}/intervene")
async def intervene_session(session_id: str, req: InterventionRequest, request: Request):
    engine = _get_engine(request)
    session = engine.get_session(session_id)
    if session is None:
        raise HTTPException(404, "Session not found")
    # P1 修复：空内容/负轮次校验——旧版 content 默认 ""，空干预照样注入
    # （priority=1.0 的空事件污染动态召回与报告引用）
    content = (req.content or "").strip()
    if not content:
        raise HTTPException(400, "干预内容不能为空")
    if req.round_number is not None and req.round_number < 0:
        raise HTTPException(400, "round_number 不能为负")
    # 修复（第二轮审计 P2-19）：scope 字段旧版被完全忽略——一律按 during
    # 注入事件，scope:"pre" 的调用方得到语义错误的注入。pre = 推演前
    # 目标（写入 pre_goals，供不可变目标注入与优化器胜利条件回退消费）。
    if (req.scope or "during").strip().lower() == "pre":
        # 问句目标归一化（与 pre-goal 端点一致）：问句不可收敛裁决
        from strategy_forge.core.goal_utils import normalize_pre_goal
        goal = normalize_pre_goal(content)

        def _mutate(cfg: dict) -> dict:
            goals = list(cfg.get("pre_goals", []) or [])
            goals.append(goal)
            cfg["pre_goals"] = goals
            return cfg
        engine.session_store.mutate_config(session_id, _mutate)
        engine.log(session_id, "intervene", f"用户推演前目标: {goal}")
        return {"session_id": session_id, "injected": "pre_goal", "scope": "pre"}
    round_num = req.round_number or (session.current_round + 1)
    # P3-5: 钳制 [1, total_rounds]——超出总轮数的生效轮次无意义（模拟到
    # total_rounds 即止），巨值污染事件记忆时序排序；负值上方已拦，
    # 此处对默认值路径一并钳制
    round_num = max(1, min(int(round_num), max(1, int(session.total_rounds or 10))))
    try:
        from strategy_forge.engine.preprocessor import DeductionPreprocessor
        # P2 修复：缓存有界化——旧版 setattr(app.state, f"_pp_{sid}", pp)
        # 每会话挂一个属性且会话删除从不清理：预处理器（持向量库连接）
        # 随历史会话数无界累积。改为集中 dict + 删除端点同步清理。
        cache = _pp_cache(request.app)
        preprocessor = cache.get(session_id)
        if preprocessor is None:
            preprocessor = DeductionPreprocessor(
                engine._data_dir.parent.parent, session_id)
            cache[session_id] = preprocessor
        # 跨区修复：add_event_memory 为同步函数（嵌入 HTTP 调用 + 向量库
        # 写入，秒级）——直接在事件循环上调用会阻塞全部在途请求（SSE
        # 心跳/状态轮询/其他会话决策）。移入线程池（同 simulator 先例）。
        await asyncio.to_thread(
            preprocessor.add_event_memory,
            content=content, agent_id="system_user",
            round_number=round_num,
            event_type="user_intervention", priority=1.0,
        )
        engine.log(session_id, "intervene", f"用户干预: {content}")
        return {"session_id": session_id, "injected": True, "round_number": round_num}
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(500, f"干预注入失败: {e}") from e


@router.post("/session/{session_id}/fsm-override")
async def fsm_override(session_id: str, req: FsmOverrideRequest, request: Request):
    """按体强制动作：在 FSM 接管时手动覆盖某智能体的下 N 轮动作（跳过 FSM 与 LLM）。"""
    engine = _get_engine(request)
    session = engine.get_session(session_id)
    if session is None:
        raise HTTPException(404, "Session not found")
    agent = (req.agent or "").strip()
    action_type = (req.action_type or "").strip()
    if not agent or not action_type:
        raise HTTPException(400, "agent 与 action_type 不能为空")
    engine.set_fsm_override(session_id, agent, action_type,
                            intensity=req.intensity, target=(req.target or "").strip(),
                            rounds=req.rounds)
    engine.log(session_id, "intervene",
               f"强制动作: {agent} → {action_type}"
               + (f"(→{req.target})" if req.target else "")
               + f" ×{max(1, int(req.rounds))}轮")
    return {"session_id": session_id, "agent": agent, "action_type": action_type,
            "rounds": max(1, int(req.rounds))}


@router.post("/session/{session_id}/pre-goal")
async def set_pre_goal(session_id: str, req: PreGoalRequest, request: Request):
    engine = _get_engine(request)
    session = engine.get_session(session_id)
    if session is None:
        raise HTTPException(404, "Session not found")
    # 问句目标归一化：「谁会掌权？」→「明确谁会掌权」（可收敛裁决，
    # 否则推演漂浮到"无实体达标"）。陈述式目标原样保留。
    from strategy_forge.core.goal_utils import normalize_pre_goal
    content = normalize_pre_goal(req.content)
    # mutate_config：config_json 读-改-写原子化（避免与暂停快照保存交错丢更新）
    def _mutate(cfg: dict) -> dict:
        pre_goals = list(cfg.get("pre_goals", []) or [])
        pre_goals.append(content)
        cfg["pre_goals"] = pre_goals
        return cfg
    data = engine.session_store.mutate_config(session_id, _mutate)
    engine.log(session_id, "pre-goal", f"推演前目标: {content}")
    return {"session_id": session_id, "pre_goals": (data or {}).get("config_json", {}).get("pre_goals", [])}


@router.post("/session/{session_id}/settings")
async def update_settings(session_id: str, req: SettingsRequest, request: Request):
    """更新推演级设置（多动作资源分配），供普通推演与优化器统一读取。"""
    engine = _get_engine(request)
    session = engine.get_session(session_id)
    if session is None:
        raise HTTPException(404, "Session not found")
    # exclude_unset：只合并请求显式携带的字段。旧版全量覆写——前端
    # persistSettings 只发多动作两项，weather/terrain 每次启停都被
    # pydantic 默认空串静默清空（它们是真实引擎输入：prompt 注入/
    # 规则修正/优化器环境）。
    updates = req.model_dump(exclude_unset=True)

    def _mutate(cfg: dict) -> dict:
        if "enable_multi_action" in updates:
            cfg["enable_multi_action"] = bool(updates["enable_multi_action"])
        if "max_actions" in updates:
            cfg["max_actions"] = max(1, int(updates["max_actions"] or 3))
        if "weather" in updates:
            cfg["weather"] = (updates["weather"] or "").strip()
        if "terrain" in updates:
            cfg["terrain"] = (updates["terrain"] or "").strip()
        return cfg
    data = engine.session_store.mutate_config(session_id, _mutate)
    cfg = (data or {}).get("config_json", {}) or {}
    return {"session_id": session_id,
            "enable_multi_action": bool(cfg.get("enable_multi_action", False)),
            "max_actions": int(cfg.get("max_actions", 3)),
            "weather": cfg.get("weather", ""), "terrain": cfg.get("terrain", "")}


@router.get("/domains")
async def list_domains_route():
    """返回所有已加载规则包的 domain / name 列表（内置 + 自定义）。"""
    from strategy_forge.core.rule_templates import list_domains as get_domains
    return {"domains": get_domains()}


class RulesUpload(BaseModel):
    domain: str
    content: str  # JSON 文本（前端 readAsText 或直接传字符串）


# 修复（A2）：domain 直接参与文件名拼接。旧版无任何校验——
# "../../evil" / "a\\b" 等可写出 custom 目录之外的任意路径（路径遍历）。
# 仅允许字母/数字/下划线/连字符/中文（\w 在 Python re 下含 CJK），≤64 字符。
_SAFE_DOMAIN_RE = re.compile(r"^[\w-]{1,64}$")
# Windows 保留设备名（本软件主战场为 Windows，防 CON.json 之类写入失败/怪癖）
_WIN_RESERVED = frozenset({
    "CON", "PRN", "AUX", "NUL",
    *(f"COM{i}" for i in range(1, 10)),
    *(f"LPT{i}" for i in range(1, 10)),
})


def _sanitize_domain(dom: str) -> str:
    if not dom:
        raise HTTPException(400, "domain 不能为空")
    if not _SAFE_DOMAIN_RE.match(dom):
        raise HTTPException(400, "domain 仅允许字母/数字/下划线/连字符/中文（≤64字符）")
    if dom.upper() in _WIN_RESERVED:
        raise HTTPException(400, "domain 为系统保留名")
    return dom


@router.post("/rules/upload")
async def upload_rules(body: RulesUpload, request: Request):
    """上传/覆盖自定义规则包 JSON。保存到 data/rule/custom/{domain}.json 并重载缓存。"""
    dom = _sanitize_domain((body.domain or "").strip())
    try:
        rule = json.loads(body.content)
    except json.JSONDecodeError:
        raise HTTPException(400, "content 无效 JSON") from None
    if "domain" not in rule:
        rule["domain"] = dom
    from strategy_forge.core.config import config
    from strategy_forge.core.rule_templates import reload_rules
    out_dir = Path(config.deduction_data_dir) / "rule" / "custom"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{dom}.json"
    # 双保险：解析后必须仍位于 custom 目录内（防 symlink/大小写怪癖逃逸）
    if not out_path.resolve().is_relative_to(out_dir.resolve()):
        raise HTTPException(400, "domain 非法")
    out_path.write_text(json.dumps(rule, indent=2, ensure_ascii=False), encoding="utf-8")
    reload_rules()
    return {"status": "ok", "domain": dom}


# ── Data export ──

@router.get("/session/{session_id}/graph")
async def get_graph_data(session_id: str, request: Request):
    engine = _get_engine(request)
    session = engine.get_session(session_id)
    if session is None:
        raise HTTPException(404, "Session not found")
    graph = engine.get_graph(session_id)
    return graph.export_graph_data()


@router.get("/session/{session_id}/timeline")
async def get_timeline(session_id: str, request: Request):
    engine = _get_engine(request)
    session = engine.get_session(session_id)
    if session is None:
        raise HTTPException(404, "Session not found")
    graph = engine.get_graph(session_id)
    try:
        return {
            "timelines": graph.get_agent_timelines(),
            "sequence": graph.get_event_sequence(),
        }
    except Exception as e:
        logger.warning("[StrategyForge] timeline query failed: %s", e)
        return {"timelines": [], "sequence": []}


@router.get("/session/{session_id}/causal")
async def get_causal(session_id: str, request: Request):
    engine = _get_engine(request)
    session = engine.get_session(session_id)
    if session is None:
        raise HTTPException(404, "Session not found")
    graph = engine.get_graph(session_id)
    try:
        sub = graph.get_causal_subgraph()
        sub["summary"] = graph.get_causal_summary()
        return sub
    except Exception as e:
        logger.warning("[StrategyForge] causal query failed: %s", e)
        return {"nodes": [], "links": [], "summary": []}


@router.get("/session/{session_id}/report")
async def get_report(session_id: str, request: Request):
    engine = _get_engine(request)
    session = engine.get_session(session_id)
    if session is None:
        raise HTTPException(404, "Session not found")
    data = engine.session_store.get(session_id)
    if data is None:
        raise HTTPException(404, "Session data not found")
    report_json = data.get("report_json", {}) or {}
    return {
        "session_id": session_id,
        "status": session.status.value,
        "report": report_json if isinstance(report_json, dict) else json.loads(report_json),
    }


@router.get("/session/{session_id}/logs")
async def get_logs(session_id: str, limit: int = Query(0), request: Request = None):
    engine = _get_engine(request)
    return engine.get_logs(session_id, limit=limit)


@router.get("/session/{session_id}/tokens")
async def get_tokens(session_id: str, request: Request):
    engine = _get_engine(request)
    from strategy_forge.core.token_counter import accumulator
    live = accumulator.get_session_stats(session_id)
    data = engine.session_store.get(session_id)
    stored: dict = {}
    if data:
        raw = data.get("token_json", {}) or {}
        if isinstance(raw, str):
            raw = json.loads(raw)
        stored = raw
    # Prefer live accumulator data; fall back to stored
    stats = live if (live and live.get("total_tokens", 0) > 0) else stored
    return {"session_id": session_id, "stats": stats}


# ── SSE Stream ──

_RUNNING_STATUSES = frozenset({
    "ontology_running", "graph_running", "agents_running",
    "simulating", "reporting", "optimizing",
})

_TERMINAL_STATUSES = frozenset({"complete", "failed", "paused"})


@router.get("/session/{session_id}/stream")
async def stream_deduction(session_id: str, request: Request):

    async def event_generator():
        engine = _get_engine(request)
        last_log_id = 0
        last_round = 0
        last_status = ""

        # 修复（F2）：支持 SSE Last-Event-ID 续传。浏览器在自动重连时会带上
        # 最后收到的事件 id，服务端据此只推增量日志，避免每次重连全量重推
        # （配合前端按 id 去重，双重保险杜绝日志爆炸）。
        resume_id = 0
        _lei = request.headers.get("last-event-id")
        if _lei:
            try:
                resume_id = int(_lei)
            except (TypeError, ValueError):
                resume_id = 0

        session = engine.get_session(session_id)
        if session is None:
            yield f"data: {json.dumps({'type': 'error', 'message': 'session not found'}, ensure_ascii=False)}\n\n"
            return
        if session.status.value not in _RUNNING_STATUSES and session.status.value not in _TERMINAL_STATUSES:
            yield f"data: {json.dumps({'type': 'status', 'status': session.status.value}, ensure_ascii=False)}\n\n"
            yield "data: [DONE]\n\n"
            return

        # Push existing logs on connect so the frontend can catch up
        # （Last-Event-ID 续传：跳过已推送过的日志，仅补增量）
        # P2 修复：after_id 增量拉取——旧版全量拉取后客户端过滤。
        # last_log_id 须以 resume_id 打底：否则 SQL 过滤后轮询阶段
        # 会把 resume_id 之前的旧行重新拉取重发。
        last_log_id = max(last_log_id, resume_id)
        existing = engine.get_logs(session_id, limit=0, after_id=resume_id)
        for log_entry in existing:
            lid = log_entry.get("id", 0)
            last_log_id = max(last_log_id, lid)
            yield f"id: {lid}\ndata: {json.dumps(log_entry, ensure_ascii=False)}\n\n"
            await asyncio.sleep(0)  # 防止大批量推送时浏览器缓冲区溢出

        # Push initial status so frontend syncs immediately
        if session.status.value:
            last_status = session.status.value
            yield f"data: {json.dumps({'type': 'status', 'status': last_status}, ensure_ascii=False)}\n\n"

        ev = engine.get_stream_event(session_id)
        ev.clear()

        while True:
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(ev.wait(), timeout=5.0)
            ev.clear()

            # 修复（P2）：会话在推演中被删除时立即退出——旧版 `if session and ...`
            # 会跳过状态/终态检查，导致每 5s 轮询一个已删除会话直到客户端断开。
            session = engine.get_session(session_id)
            if session is None:
                yield "data: [DONE]\n\n"
                return

            # ── push new log entries ──
            # P2 修复：after_id 增量拉取——旧版每 5s 全量拉取再客户端过滤，
            # 长会话×多 SSE 客户端时 DB 读取/序列化开销线性放大
            new_logs = engine.get_logs(session_id, limit=0, after_id=last_log_id)
            for log_entry in new_logs:
                lid = log_entry.get("id", 0)
                last_log_id = max(last_log_id, lid)
                yield f"id: {lid}\ndata: {json.dumps(log_entry, ensure_ascii=False)}\n\n"

            # ── push round-complete event (triggers graph/timeline/dashboard refresh) ──
            rd = engine.get_round_data(session_id)
            cr = rd.get("round", 0)
            if cr > last_round:
                last_round = cr
                payload: dict[str, Any] = {"type": "round", "round": cr, "total": rd.get("total", 0)}
                snap = engine.get_round_snapshot(session_id)
                if snap:
                    payload["snapshot"] = snap
                yield f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"

            # ── push status changes (every transition, not just terminal) ──
            if session.status.value != last_status:
                last_status = session.status.value
                yield f"data: {json.dumps({'type': 'status', 'status': last_status}, ensure_ascii=False)}\n\n"

            # ── check terminal status ──
            if session.status.value in _TERMINAL_STATUSES:
                yield "data: [DONE]\n\n"
                engine.cleanup_events(session_id)
                return

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "Connection": "keep-alive"},
    )


def _get_engine(request: Request):
    """Lazy-init the DeductionEngine on the FastAPI app state."""
    return _get_engine_from_app(request.app)


def _get_engine_from_app(app):
    """与 _get_engine 相同的懒初始化，但面向无 Request 的启动场景。"""
    engine = getattr(app.state, "forge_engine", None)
    if engine is None:
        from strategy_forge.core.config import config
        from strategy_forge.engine.engine import DeductionEngine
        engine = DeductionEngine(config.project_root)
        app.state.forge_engine = engine
    return engine


def reconcile_zombie_sessions(app) -> int:
    """启动时对账僵尸会话：上次进程崩溃/重启遗留的 running 状态 → 置 failed。

    修复（A6/P2-14）：后端被杀死或崩溃后，内存中的 asyncio 推演任务随进程
    消失，但 SQLite 中会话状态停留在 simulating/ontology_running 等——前端
    永远显示"推演中"，/start 又被运行守卫 409 拦截，用户只能强制删除会话。
    启动时统一将这些孤儿状态置为 failed 并写明原因，用户可直接重新开始。
    （DeductionEngine.__init__ 轻量：仅建目录 + 打开 SQLite，Kuzu 图懒加载。）
    """
    engine = _get_engine_from_app(app)
    fixed = 0
    try:
        sessions = engine.session_store.list_all(limit=500)
    except Exception:
        logger.exception("[StrategyForge] 启动对账：读取会话列表失败")
        return 0
    for s in sessions:
        st = (s.get("status") or "").strip()
        if st in _RUNNING_STATUSES:
            try:
                engine.session_store.update(
                    s["id"],
                    status="failed",
                    error="推演因后端进程重启而中断（僵尸会话已自动对账）。"
                          "可强制删除会话后重建，或直接重新开始。",
                )
                engine.log(s["id"], "control",
                           "启动对账：进程重启遗留的运行中状态已置为 failed")
                fixed += 1
            except Exception:
                logger.exception("[StrategyForge] 启动对账：会话 %s 处理失败", s.get("id"))
    if fixed:
        logger.warning("[StrategyForge] 启动对账：%d 个僵尸会话已置为 failed", fixed)
    return fixed
