"""GUI 模式文件日志回退测试（区8-F8-1）。

背景：PyInstaller console=False 冻结运行时 sys.stderr 为 None → gui_mode
走文件日志；旧版硬编码写"可执行文件同级"，安装到 C:\\Program Files 且
非管理员用户启动时 FileHandler 抛 PermissionError → 后端启动即崩
（Tauri 壳已记录"启动成功"，用户只见空窗口）。修复为回退
%LOCALAPPDATA%\\StrategyForge\\logs，再失败降级 NullHandler 保进程。
"""
import logging

from strategy_forge import main as m


def test_gui_log_handler_primary(tmp_path, monkeypatch):
    """常规：日志落可执行文件同级（保持历史行为）。"""
    bindir = tmp_path / "bin"
    bindir.mkdir()
    monkeypatch.setattr(m.sys, "executable", str(bindir / "python.exe"))
    handler, path = m._gui_log_handler()
    assert path == str(bindir / "strategy_forge.log")
    assert (bindir / "strategy_forge.log").exists()
    assert not isinstance(handler, logging.NullHandler)


def test_gui_log_handler_fallback_when_unwritable(tmp_path, monkeypatch):
    """安装目录不可写（不存在盘符路径模拟 Program Files 权限拒绝）→
    回退 LOCALAPPDATA\\StrategyForge\\logs 且目录被创建。"""
    monkeypatch.setattr(m.sys, "executable", r"Z:\no_such_dir_xyz\python.exe")
    fake_local = tmp_path / "LOCALAPPDATA"
    monkeypatch.setenv("LOCALAPPDATA", str(fake_local))
    handler, path = m._gui_log_handler()
    assert not isinstance(handler, logging.NullHandler)
    expected = fake_local / "StrategyForge" / "logs" / "strategy_forge.log"
    assert path == str(expected)
    assert expected.parent.is_dir()


def test_gui_log_handler_last_resort_nullhandler(tmp_path, monkeypatch):
    """两级都失败 → NullHandler 降级，进程存活优先于日志。

    分支1：LOCALAPPDATA 指向不可写路径（不存在盘符模拟）→ 回退目录
    创建失败 → NullHandler。
    分支2：LOCALAPPDATA 为空 → 走 expanduser("~")（Windows 读
    USERPROFILE），同样不可写 → NullHandler。
    """
    monkeypatch.setattr(m.sys, "executable", r"Z:\no_such_dir_xyz\python.exe")
    monkeypatch.setenv("LOCALAPPDATA", r"Z:\no_such_dir_xyz")
    handler, path = m._gui_log_handler()
    assert isinstance(handler, logging.NullHandler)
    assert path == "<logging unavailable>"

    monkeypatch.setenv("LOCALAPPDATA", "")
    monkeypatch.setenv("USERPROFILE", r"Z:\no_such_home")
    handler2, path2 = m._gui_log_handler()
    assert isinstance(handler2, logging.NullHandler)
    assert path2 == "<logging unavailable>"
