"""版本一致性护栏：四个版本源必须完全一致。

版本源及其消费方：
- pyproject.toml          release.yml 据此生成发布 tag（workflow_dispatch
                          留空 tag 时）与 pip 安装版本
- strategy_forge.__init__ 后端 /health 上报的 version（main.py BACKEND_VERSION）
- tauri.conf.json         Tauri 应用版本（安装包/更新展示）
- Cargo.toml [package]    CARGO_PKG_VERSION——Tauri 壳"同版本健康后端复用"
                          判定（main.rs launch_backend）拿它与 /health version
                          比对；失配则每次启动都走"旧版残留→杀进程重启"路径

任一处漏改的后果：
- __init__ 与 Cargo.toml 失配 → 壳复用判定恒失败，每次启动误报"旧版本
  后端占用"并 taskkill 重启（可自愈但浪费且污染 launcher.log）
- pyproject 与其余失配 → 发布 tag 版本号与实际产物脱节

本测试同时防止未来引入第五个版本源时遗漏同步。
"""
import json
import re
import tomllib
from pathlib import Path

import strategy_forge

_ROOT = Path(__file__).resolve().parents[1]


def _cargo_version() -> str:
    """从 Cargo.toml [package] 段提取 version（首个裸 version 赋值行）。"""
    text = (_ROOT / "apps" / "strategy-forge" / "src-tauri" / "Cargo.toml").read_text(
        encoding="utf-8")
    m = re.search(r'^version\s*=\s*"([^"]+)"', text, re.M)
    assert m, "Cargo.toml 未找到 version 字段"
    return m.group(1)


def test_versions_consistent() -> None:
    pyproject = tomllib.loads(
        (_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    tauri_conf = json.loads(
        (_ROOT / "apps" / "strategy-forge" / "src-tauri" / "tauri.conf.json")
        .read_text(encoding="utf-8"))
    versions = {
        "pyproject.toml": pyproject["project"]["version"],
        "strategy_forge.__version__": strategy_forge.__version__,
        "tauri.conf.json": tauri_conf["version"],
        "Cargo.toml": _cargo_version(),
    }
    assert len(set(versions.values())) == 1, f"版本源不一致: {versions}"
