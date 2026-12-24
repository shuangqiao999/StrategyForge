"""端口守卫回归测试（Windows SO_REUSEADDR 静默双绑定防护）。

背景（历史事故）：4 个僵尸后端与 1 个新后端同时监听 8000——Windows 的
SO_REUSEADDR 允许叠加绑定（POSIX 语义会直接 EADDRINUSE），请求轮转分发，
新旧代码行为混杂且毫无察觉；双开 Kuzu 库另有写损坏风险。

守卫决策矩阵（ensure_port_available）：
  端口空闲                      → 放行
  同版本健康 StrategyForge       → 复用 exit 0
  旧版/无版本 StrategyForge      → 定向清除全部监听 PID 后放行
  无响应且映像名=打包后端 exe    → 定向清除后放行
  其他程序 / 无法识别            → 报错 exit 1（绝不误杀）
"""
import json
import socket
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

import strategy_forge.main as gm


class _Seq:
    """按调用次序返回预设值；用尽后保持最后值（模拟端口状态变化）。"""

    def __init__(self, values):
        self.values = list(values)

    def __call__(self, *args, **kwargs):
        return self.values.pop(0) if len(self.values) > 1 else self.values[0]


def _track_kills(monkeypatch):
    killed: list[int] = []
    monkeypatch.setattr(gm, "_kill_pid", lambda pid: (killed.append(pid), True)[1])
    return killed


# ── 真实 socket 探测（不打桩） ──


def test_port_is_free_detects_real_listener():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    s.listen(1)
    port = s.getsockname()[1]
    try:
        assert gm._port_is_free("127.0.0.1", port, timeout=1.0) is False
    finally:
        s.close()
    assert gm._port_is_free("127.0.0.1", port, timeout=1.0) is True


def test_port_is_free_maps_wildcard_host():
    # 0.0.0.0 作为绑定地址时探测目标归一到回环；对空闲端口应判"空闲"
    assert gm._port_is_free("0.0.0.0", 1, timeout=0.5) is True


def test_probe_health_real_server():
    """起一个最小 HTTP 服务返回 /health JSON，验证探测与解析全链路。"""

    class _H(BaseHTTPRequestHandler):
        def do_GET(self):
            body = json.dumps(
                {"status": "ok", "service": "StrategyForge", "version": "9.9.9"}
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _H)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        info = gm._probe_health(srv.server_address[1])
        assert info == {
            "status": "ok", "service": "StrategyForge", "version": "9.9.9"}
    finally:
        srv.shutdown()
        srv.server_close()


def test_probe_health_unresponsive_returns_none():
    # 只监听不回包的 socket：urlopen 应超时/失败 → None（挂死后端形态）
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    s.listen(1)
    port = s.getsockname()[1]
    try:
        assert gm._probe_health(port, timeout=0.5) is None
    finally:
        s.close()


# ── netstat / tasklist 解析（纯函数） ──

NETSTAT_SAMPLE = """\
活动连接

  协议  本地地址          外部地址          状态           PID
  TCP    0.0.0.0:135          0.0.0.0:0              LISTENING       1096
  TCP    127.0.0.1:8000       0.0.0.0:0              LISTENING       8704
  TCP    127.0.0.1:8000       0.0.0.0:0              LISTENING       4776
  TCP    [::1]:8000           [::]:0                 LISTENING       999
  TCP    127.0.0.1:18000      0.0.0.0:0              LISTENING       1234
  TCP    127.0.0.1:52345      127.0.0.1:8000         ESTABLISHED     5678
  TCP    127.0.0.1:8000       127.0.0.1:52345        ESTABLISHED     8704
  UDP    0.0.0.0:500          *:*                    1111
"""


def test_parse_netstat_filters_port_status_and_dedups():
    # 排除：其他端口(18000)/非 LISTENING(ESTABLISHED)/UDP/本地端口碰巧≠8000
    assert gm._parse_netstat(NETSTAT_SAMPLE, 8000) == [8704, 4776, 999]


def test_parse_netstat_no_match():
    assert gm._parse_netstat(NETSTAT_SAMPLE, 9999) == []
    assert gm._parse_netstat("", 8000) == []


TASKLIST_HIT = '"strategy-forge-backend.exe","8704","Console","1","45,120 K"\r\n'
TASKLIST_MISS = "信息: 没有运行的任务带有指定标准。\r\n"


def test_parse_tasklist_image():
    assert gm._parse_tasklist_image(TASKLIST_HIT) == "strategy-forge-backend.exe"
    assert gm._parse_tasklist_image(TASKLIST_MISS) == ""
    assert gm._parse_tasklist_image("") == ""


# ── 决策矩阵（打桩） ──


def test_free_port_passes(monkeypatch):
    monkeypatch.setattr(gm, "_port_is_free", lambda *a, **k: True)
    killed = _track_kills(monkeypatch)
    gm.ensure_port_available("127.0.0.1", 8000)  # 正常返回 = 放行
    assert killed == []


def test_same_version_healthy_reuses(monkeypatch):
    monkeypatch.setattr(gm, "_port_is_free", lambda *a, **k: False)
    monkeypatch.setattr(gm, "_probe_health", lambda *a, **k: {
        "status": "ok", "service": "StrategyForge", "version": gm.BACKEND_VERSION})
    killed = _track_kills(monkeypatch)
    with pytest.raises(SystemExit) as ei:
        gm.ensure_port_available("127.0.0.1", 8000)
    assert ei.value.code == 0  # 复用退出，不启动第二实例
    assert killed == []  # 健康后端绝不清除


def test_stale_version_evicts_all_listeners_then_starts(monkeypatch):
    # 端口序列：初探(占用) → 清除等待首轮(仍占用) → 已释放
    monkeypatch.setattr(gm, "_port_is_free", _Seq([False, False, True]))
    monkeypatch.setattr(gm, "_probe_health", lambda *a, **k: {
        "status": "ok", "service": "StrategyForge", "version": "0.0.1"})
    monkeypatch.setattr(gm, "_listening_pids", lambda port: [8704, 4776, 999])
    killed = _track_kills(monkeypatch)
    monkeypatch.setattr(gm.time, "sleep", lambda s: None)
    gm.ensure_port_available("127.0.0.1", 8000)  # 清除成功 → 放行启动
    # 整端口清除：多批僵尸（历史事故 4 个监听者）一次清干净
    assert killed == [8704, 4776, 999]


def test_unresponsive_backend_exe_evicted(monkeypatch):
    # /health 无响应（挂死），但映像名确认是打包后端 → 清除后放行
    monkeypatch.setattr(gm, "_port_is_free", _Seq([False, True]))
    monkeypatch.setattr(gm, "_probe_health", lambda *a, **k: None)
    monkeypatch.setattr(gm, "_listening_pids", lambda port: [8704])
    monkeypatch.setattr(gm, "_image_name",
                        lambda pid: "strategy-forge-backend.exe")
    killed = _track_kills(monkeypatch)
    monkeypatch.setattr(gm.time, "sleep", lambda s: None)
    gm.ensure_port_available("127.0.0.1", 8000)
    assert killed == [8704]


def test_eviction_failure_errors_out(monkeypatch):
    # taskkill 失败（权限不足）→ 多轮重试后带诊断报错退出
    monkeypatch.setattr(gm, "_port_is_free", lambda *a, **k: False)
    monkeypatch.setattr(gm, "_probe_health", lambda *a, **k: {
        "service": "StrategyForge", "version": "0.0.1"})
    monkeypatch.setattr(gm, "_listening_pids", lambda port: [8704])
    monkeypatch.setattr(gm, "_kill_pid", lambda pid: False)
    monkeypatch.setattr(gm.time, "sleep", lambda s: None)

    class _FastClock:
        def __init__(self):
            self.t = 0.0

        def monotonic(self):
            self.t += 2.0
            return self.t

    monkeypatch.setattr(gm.time, "monotonic", _FastClock().monotonic)
    with pytest.raises(SystemExit) as ei:
        gm.ensure_port_available("127.0.0.1", 8000)
    assert ei.value.code == 1


def test_foreign_service_conflicts_and_never_kills(monkeypatch):
    # /health 表明是其他程序 → 报错退出，绝不误杀
    monkeypatch.setattr(gm, "_port_is_free", lambda *a, **k: False)
    monkeypatch.setattr(gm, "_probe_health",
                        lambda *a, **k: {"service": "nginx"})
    # 封闭性：打桩真实 PID/映像名查找。health 为外部程序时守卫仍会走
    # _listening_pids/_image_name 真实路径（main.py ensure_port_available 尾段）；
    # 若真实 8000 端口恰有残留后端监听，映像名检查会判"无响应后端"并真杀
    # 真实进程——测试既误报失败，更误杀运行中的后端（2026-12-25 实测：
    # 冒烟残留 backend 被本测试击杀）。与下方 unresponsive_foreign 测试
    # 同口径打桩，使判定与真实端口状态无关。
    monkeypatch.setattr(gm, "_listening_pids", lambda port: [4321])
    monkeypatch.setattr(gm, "_image_name", lambda pid: "nginx.exe")
    killed = _track_kills(monkeypatch)
    with pytest.raises(SystemExit) as ei:
        gm.ensure_port_available("127.0.0.1", 8000)
    assert ei.value.code == 1
    assert killed == []


def test_unresponsive_foreign_image_conflicts_and_never_kills(monkeypatch):
    # 无响应且映像名不是打包后端 → 报错退出，绝不误杀
    monkeypatch.setattr(gm, "_port_is_free", lambda *a, **k: False)
    monkeypatch.setattr(gm, "_probe_health", lambda *a, **k: None)
    monkeypatch.setattr(gm, "_listening_pids", lambda port: [4321])
    monkeypatch.setattr(gm, "_image_name", lambda pid: "chrome.exe")
    killed = _track_kills(monkeypatch)
    with pytest.raises(SystemExit) as ei:
        gm.ensure_port_available("127.0.0.1", 8000)
    assert ei.value.code == 1
    assert killed == []


def test_evict_wait_race_same_version_appears(monkeypatch):
    # 清除失败但兜底再探发现同版本健康后端（竞态）→ 复用退出而非报错
    monkeypatch.setattr(gm, "_port_is_free", lambda *a, **k: False)
    seq = {"n": 0}

    def _health(port):
        seq["n"] += 1
        if seq["n"] == 1:
            return {"service": "StrategyForge", "version": "0.0.1"}  # 初探：旧版
        return {"service": "StrategyForge",
                "version": gm.BACKEND_VERSION}  # 兜底再探：同版本已就绪

    monkeypatch.setattr(gm, "_probe_health", _health)
    monkeypatch.setattr(gm, "_listening_pids", lambda port: [8704])
    monkeypatch.setattr(gm, "_kill_pid", lambda pid: False)
    monkeypatch.setattr(gm.time, "sleep", lambda s: None)

    class _FastClock:
        def __init__(self):
            self.t = 0.0

        def monotonic(self):
            self.t += 2.0
            return self.t

    monkeypatch.setattr(gm.time, "monotonic", _FastClock().monotonic)
    with pytest.raises(SystemExit) as ei:
        gm.ensure_port_available("127.0.0.1", 8000)
    assert ei.value.code == 0
