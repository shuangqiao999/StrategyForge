"""StrategyForge API application.

Creates the FastAPI app with CORS middleware, startup reconciliation,
and deduction routes.
"""
import logging
import os as _os
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles

from strategy_forge import __version__

from .config_routes import router as config_router
from .routes import router as forge_router

logger = logging.getLogger(__name__)

# 修复（A3）：CORS 从 allow_origins=["*"] 收紧为本机白名单。
# 后端只绑定 127.0.0.1:8000，但任意网页的 JS 仍可向 localhost 发起请求
# （drive-by 攻击面）。仅放行：
#   - 打包模式后端自服务前端（127.0.0.1/localhost:8000）
#   - Vite 开发服务器（*:5173）
#   - Tauri WebView origin（Windows http://tauri.localhost / macOS tauri://localhost）
# 特殊部署可用 FORGE_CORS_ORIGINS（逗号分隔）追加。
_ALLOWED_ORIGINS = [
    "http://127.0.0.1:8000",
    "http://localhost:8000",
    "http://127.0.0.1:5173",
    "http://localhost:5173",
    "tauri://localhost",
    "http://tauri.localhost",
]
_extra_origins = _os.environ.get("FORGE_CORS_ORIGINS", "").strip()
if _extra_origins:
    _ALLOWED_ORIGINS.extend(o.strip() for o in _extra_origins.split(",") if o.strip())


@asynccontextmanager
async def lifespan(app: FastAPI):
    # 修复（A6/P2-14）：启动对账——上次进程崩溃/重启遗留的"运行中"僵尸
    # 会话统一置 failed，否则前端永远显示推演中且 /start 被 409 拦截。
    from .routes import reconcile_books, reconcile_zombie_sessions
    try:
        reconcile_zombie_sessions(app)
    except Exception:
        logger.exception("[StrategyForge] 启动对账失败（不影响服务启动）")
    # P2: 书籍摄入对账——ingesting 残留置 failed（可重试断点续传）
    try:
        reconcile_books(app)
    except Exception:
        logger.exception("[StrategyForge] 书籍对账失败（不影响服务启动）")
    yield


app = FastAPI(
    title="StrategyForge",
    description="专职战略决策推演工具",
    version=__version__,
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=_ALLOWED_ORIGINS,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(forge_router)
app.include_router(config_router)


@app.get("/health")
async def health():
    # version 供 Tauri 启动器做"端口占用者版本校验"（F4）：
    # 8000 被旧版本后端残留占用时，启动器可识别并提示，而非静默复用。
    # 注意：本路由必须注册在 SPA catch-all 之前（见下方 frontend 块）——
    # FastAPI 按注册顺序匹配，catch-all 吞掉 /health 会让启动器把
    # HTML 当健康响应，误判"被非 StrategyForge 服务占用"甚至 taskkill
    # 健康的旧后端（第二轮审计 P2-8）。
    return {"status": "ok", "service": "StrategyForge", "version": app.version}


# 修复（第二轮审计 P2-13）：Host 头校验防 DNS rebinding。服务仅绑定
# 127.0.0.1，但恶意域名可解析到回环地址使浏览器视为同源（CORS 完全
# 失效）。仅放行回环/本地主机名（任意端口：dev 代理与打包模式并存）。
_ALLOWED_HOST_NAMES = frozenset({"127.0.0.1", "localhost", "tauri.localhost", "[::1]"})


@app.middleware("http")
async def _host_guard(request, call_next):
    from fastapi.responses import PlainTextResponse
    host = (request.headers.get("host") or "").strip().lower()
    if host:
        hostname = host.rsplit(":", 1)[0] if host.count(":") == 1 else host
        # IPv6 形如 [::1]:8000
        if hostname.startswith("["):
            hostname = hostname.split("]", 1)[0] + "]"
        if hostname not in _ALLOWED_HOST_NAMES:
            return PlainTextResponse("Forbidden host", status_code=403)
    return await call_next(request)


# 前端静态文件（打包模式自动服务；开发模式 Vite 代理到本机 5173）
_frontend_dir = _os.path.join(_os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))), "frontend")
if _os.path.isdir(_frontend_dir):
    app.mount("/assets", StaticFiles(directory=_os.path.join(_frontend_dir, "assets")), name="assets")

    @app.get("/{full_path:path}", response_class=HTMLResponse)
    async def _spa_fallback(full_path: str = ""):
        index_path = _os.path.join(_frontend_dir, "index.html")
        if _os.path.isfile(index_path):
            return FileResponse(index_path)
        from fastapi.responses import PlainTextResponse
        return PlainTextResponse("StrategyForge API", status_code=404)
