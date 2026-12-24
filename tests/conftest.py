"""pytest 全局配置：路径与规则目录引导。

修复（P0-6）：此前 tests/ 无 conftest.py，依赖 `sys.path.insert` 的脚本式
测试文件在 pytest 收集时找不到 strategy_forge 包；统一在此引导。

- 手动 E2E 脚本（test_e2e_server / test_pipeline_fast / test_arch_refactor /
  test_entity_registry / test_entity_id_preservation）各自在模块顶部
  `pytest.skip(allow_module_level=True)` 隔离，不参与离线基线。
- 离线基线（test_accuracy_fixes 等）无需外部依赖，直接可跑。
"""
import os
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
_SRC = _ROOT / "src"

if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

# 规则包目录：仓库内 data/rule 为开发模式事实源（setdefault 允许 CI/环境覆盖）
os.environ.setdefault("FORGE_RULE_DIR", str(_ROOT / "data" / "rule"))
