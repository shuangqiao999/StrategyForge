"""StrategyForge CLI entry point — `strategy-forge serve`."""
from __future__ import annotations

import argparse
import json
import logging
import re
import socket
import subprocess
import sys
import time
import urllib.request

import strategy_forge

# Python 侧单一版本源（strategy_forge.__init__.__version__）
BACKEND_VERSION = strategy_forge.__version__

logger = logging.getLogger("strategy_forge.main")

# 打包后端映像名：端口守卫据此把"挂死无响应的占用者"认定为残留的自己人
# （生产环境 8000 端口只应跑打包后端），从而安全地定向清除。
_BACKEND_IMAGE = "strategy-forge-backend.exe"

# Windows：netstat/taskkill/tasklist 子进程不弹控制台窗口
_NO_WINDOW = 0x0800_0000 if sys.platform == "win32" else 0


# ══════════════════ 端口守卫（静默双绑定防护） ══════════════════
# 历史事故：4 个僵尸后端与 1 个新后端同时监听 8000——Windows 的
# SO_REUSEADDR 语义允许后启动的进程绑定已被监听的端口（POSIX 语义下会
# 直接 EADDRINUSE 失败），于是请求在多个监听者间轮转分发：用户在前端看到
# 新旧代码行为混杂的飘忽结果且毫无察觉；双打开同一 Kuzu 库另有写损坏风险。
# Tauri 壳启动器已有探测+清理（main.rs F4），但手动启动、脚本启动与竞态
# 窗口都不经过壳，守卫必须落在后端入口本身。


def _port_is_free(host: str, port: int, timeout: float = 0.5) -> bool:
    """端口是否有进程在监听。纯客户端 connect 探测（本端不设 SO_REUSEADDR，
    不受其叠加绑定语义影响）；探测地址归一：0.0.0.0/* → 127.0.0.1。

    三态裁决：
    - 握手成功            → 确有监听（挂死后端的内核 backlog 同样会完成
                            握手，故"连得上"必为占用）
    - 连接被拒            → 端口空闲
    - 超时/其他异常       → 歧义。某些安全软件把回环 RST 转为丢包，空闲
                            端口也表现为超时；backlog 满的挂死监听同样超时。
                            用 netstat 内核状态裁决，不靠猜。"""
    probe_host = "127.0.0.1" if host in ("0.0.0.0", "", "*") else host
    try:
        with socket.create_connection((probe_host, port), timeout=timeout):
            return False
    except ConnectionRefusedError:
        return True
    except OSError:
        return not _listening_pids(port)


def _probe_health(port: int, timeout: float = 2.0) -> dict | None:
    """GET /health 并解析 JSON；超时/非 200/非 JSON/非对象 → None。"""
    url = f"http://127.0.0.1:{port}/health"
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            if resp.status != 200:
                return None
            data = json.loads(resp.read().decode("utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, ValueError):
        # URLError/HTTPError ⊂ OSError；JSONDecodeError ⊂ ValueError；
        # 对端挂死不回包时 urlopen 超时同样落在这里。
        return None


def _run_quiet(cmd: list[str], timeout: float = 10.0) -> str:
    """运行系统工具取 stdout；失败/超时返回空串。数据行（PID/端口/映像名）
    均为 ASCII，中文 Windows 的本地化标题行解码失败不影响解析。"""
    try:
        r = subprocess.run(
            cmd, capture_output=True, timeout=timeout, creationflags=_NO_WINDOW,
        )
        return (r.stdout or b"").decode("utf-8", errors="replace")
    except (OSError, subprocess.TimeoutExpired):
        return ""


def _parse_netstat(text: str, port: int) -> list[int]:
    """从 netstat -ano 输出解析 LISTENING 指定 TCP 端口的 PID（去重保序）。"""
    pat = re.compile(r"\bTCP\s+\S+:(\d+)\s+\S+\s+LISTENING\s+(\d+)\s*$")
    pids: list[int] = []
    for line in text.splitlines():
        mm = pat.search(line)
        if mm and int(mm.group(1)) == port:
            pid = int(mm.group(2))
            if pid not in pids:
                pids.append(pid)
    return pids


def _listening_pids(port: int) -> list[int]:
    return _parse_netstat(_run_quiet(["netstat", "-ano", "-p", "TCP"]), port)


def _parse_tasklist_image(text: str) -> str:
    """从 tasklist /FO CSV /NH 输出取首列映像名；无匹配任务 → ""。"""
    for line in text.splitlines():
        line = line.strip()
        if line.startswith('"'):
            end = line.find('"', 1)
            if end > 1:
                return line[1:end]
    return ""


def _image_name(pid: int) -> str:
    return _parse_tasklist_image(
        _run_quiet(["tasklist", "/FI", f"PID eq {pid}", "/FO", "CSV", "/NH"]))


def _kill_pid(pid: int) -> bool:
    try:
        r = subprocess.run(
            ["taskkill", "/PID", str(pid), "/F"],
            capture_output=True, timeout=15, creationflags=_NO_WINDOW,
        )
        return r.returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def _evict_port_listeners(port: int, max_rounds: int = 3,
                          wait_seconds: float = 5.0) -> bool:
    """清除端口上全部监听进程并等待端口释放；返回是否成功。

    整端口清除的依据：到达这里时占用者已被决策层认定为 StrategyForge
    （版本不符，或映像名确认为打包后端）。同一固定端口上共存的监听者
    只能是同一泄漏机制的兄弟僵尸——异类程序若也叠加绑定，其 /health
    响应早在决策层就被拦下。逐 PID 定向 taskkill，不误伤无关进程。"""
    for _ in range(max_rounds):
        pids = _listening_pids(port)
        for pid in pids:
            logger.warning("[端口守卫] 清除残留后端进程 PID %d", pid)
            _kill_pid(pid)
        deadline = time.monotonic() + wait_seconds
        while time.monotonic() < deadline:
            if _port_is_free("127.0.0.1", port):
                if pids:
                    logger.info("[端口守卫] 端口 %d 已释放（清除 PID %s）",
                                port, pids)
                return True
            time.sleep(0.3)
        # 本轮未释放：可能仍有残留批次或权限不足，进入下一轮重试
    return False


def _clear_and_verify(port: int) -> None:
    """执行清除并验证端口释放；失败则带可操作诊断报错退出。"""
    if _evict_port_listeners(port):
        return
    # 兜底再探：清除期间若恰有同版本健康后端就绪（竞态），改为复用退出
    h = _probe_health(port)
    if (h and h.get("service") == "StrategyForge"
            and h.get("version") == BACKEND_VERSION):
        logger.warning("[端口守卫] 端口 %d 已有同版本健康后端，本进程退出以复用",
                       port)
        sys.exit(0)
    logger.error(
        "[端口守卫] 端口 %d 清理失败（可能权限不足或进程不可见）。"
        "请手动结束后重试：netstat -ano | findstr :%d 定位 PID 后 "
        "taskkill /PID <pid> /F", port, port)
    sys.exit(1)


def ensure_port_available(host: str, port: int) -> None:
    """启动前端口守卫。决策矩阵：

    | 占用者状态                      | 动作                |
    |---------------------------------|---------------------|
    | 端口空闲                         | 放行，正常启动       |
    | 同版本健康 StrategyForge          | 复用，exit 0         |
    | 旧版/无版本 StrategyForge         | 定向清除后放行        |
    | 无响应且映像名=打包后端 exe       | 定向清除后放行        |
    | 其他程序 / 无法识别               | 报错 exit 1（绝不误杀）|
    """
    if _port_is_free(host, port):
        return

    health = _probe_health(port)
    if health is not None and health.get("service") == "StrategyForge":
        if health.get("version") == BACKEND_VERSION:
            logger.warning(
                "[端口守卫] 端口 %d 已有同版本 (v%s) 健康后端在听，"
                "本进程退出以复用（不再启动第二实例）", port, BACKEND_VERSION)
            sys.exit(0)
        logger.warning(
            "[端口守卫] 端口 %d 被旧版本 StrategyForge 后端占用 "
            "(占用者 v%s，当前 v%s)，尝试清理",
            port, health.get("version") or "未知", BACKEND_VERSION)
        _clear_and_verify(port)
        return

    # 无有效健康响应：可能是挂死的后端（TCP 可连但不回包）。仅当全部监听
    # 进程映像名确认是打包后端 exe 时才清除——绝不误杀其他程序。
    pids = _listening_pids(port)
    if pids and all(_image_name(p).lower() == _BACKEND_IMAGE for p in pids):
        logger.warning(
            "[端口守卫] 端口 %d 被无响应的后端进程占用 (PIDs %s)，尝试清理",
            port, pids)
        _clear_and_verify(port)
        return

    logger.error(
        "[端口守卫] 端口 %d 被其他程序占用或无法识别（监听 PID: %s）。"
        "拒绝启动以避免静默双绑定；请释放端口后重试"
        "（netstat -ano | findstr :%d 可定位占用进程）",
        port, pids or "未知", port)
    sys.exit(1)


def _gui_log_handler() -> tuple[logging.Handler, str]:
    """GUI 模式（PyInstaller console=False）文件日志 handler 及其路径。

    主路径在可执行文件同级（保持历史行为）；安装目录不可写时（如
    C:\\Program Files + 非管理员用户，FileHandler 抛 PermissionError 会令
    后端启动即崩——Tauri 侧已记录"启动成功"、用户只见空窗口）回退
    %LOCALAPPDATA%\\StrategyForge\\logs（与 Tauri 壳 launcher.log 同处，
    便于联合排查）；再失败降级 NullHandler 保进程存活（无日志的后端
    好过没有后端）。
    """
    import os

    log_path = os.path.join(os.path.dirname(sys.executable), "strategy_forge.log")
    try:
        return logging.FileHandler(log_path, encoding="utf-8"), log_path
    except OSError:
        pass
    local = os.environ.get("LOCALAPPDATA") or os.path.expanduser("~")
    fallback_dir = os.path.join(local, "StrategyForge", "logs")
    try:
        os.makedirs(fallback_dir, exist_ok=True)
        log_path = os.path.join(fallback_dir, "strategy_forge.log")
        return logging.FileHandler(log_path, encoding="utf-8"), log_path
    except OSError:
        return logging.NullHandler(), "<logging unavailable>"


# ══════════════════════════ CLI 入口 ══════════════════════════


def main():
    parser = argparse.ArgumentParser(prog="strategy-forge", description="StrategyForge — 战略决策推演")
    sub = parser.add_subparsers(dest="command")

    serve_parser = sub.add_parser("serve", help="启动 API 服务器")
    serve_parser.add_argument("--host", default="127.0.0.1", help="监听地址")
    serve_parser.add_argument("--port", type=int, default=8000, help="监听端口")
    serve_parser.add_argument("--reload", action="store_true", help="开发模式热重载")

    run_parser = sub.add_parser("run", help="执行单次推演任务")
    run_parser.add_argument("text", help="推演材料或文件路径")

    args = parser.parse_args()

    if args.command == "serve":
        import uvicorn

        gui_mode = sys.stderr is None or not hasattr(sys.stderr, "isatty")

        if gui_mode:
            # Windows GUI subsystem (PyInstaller console=False): stderr/stdout 为 None,
            # uvicorn 的 DefaultFormatter.__init__ 调用 sys.stderr.isatty() 会崩溃。
            # 改用文件日志，禁用 uvicorn 内部的 dictConfig。
            _log_handler, log_path = _gui_log_handler()
            logging.basicConfig(
                level=logging.INFO,
                format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
                handlers=[_log_handler],
            )
            logging.getLogger("strategy_forge").info("Backend starting (GUI mode, log=%s)", log_path)

        # P1 修复：先导入 api 模块再跑端口守卫——守卫检查与 uvicorn 绑定
        # 之间存在竞态窗口；旧版守卫先行、随后才做重量级导入（kuzu/sqlite_vec/
        # fastapi 全链，数秒级），窗口内第三方进程可抢占端口造成静默双绑定。
        # 预先导入（模块级缓存）把守卫与绑定之间的间隔缩到毫秒级。
        import strategy_forge.api  # noqa: F401

        # 端口守卫：必须在 uvicorn 绑定之前执行——Windows SO_REUSEADDR 下
        # 绑定"已被占用"的端口不会报错而是静默共存（僵尸后端轮转接请求、
        # 新旧行为混杂、Kuzu 双开写损坏）。守卫失败直接 sys.exit，绝不带病启动。
        ensure_port_available(args.host, args.port)

        if gui_mode:
            uvicorn.run(
                "strategy_forge.api:app",
                host=args.host,
                port=args.port,
                reload=False,
                log_config=None,
                access_log=False,
            )
        else:
            uvicorn.run(
                "strategy_forge.api:app",
                host=args.host,
                port=args.port,
                reload=args.reload,
                log_level="info",
            )
    elif args.command == "run":
        print("单次推演模式暂未实现，请使用 serve 模式启动 API 服务")
        sys.exit(1)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
