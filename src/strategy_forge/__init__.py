# StrategyForge — 战略决策推演工具

# Python 侧单一版本源：api FastAPI version 与 main 端口守卫均引用本值。
# 发布时与 pyproject.toml / tauri.conf.json 的 version 手动同步。
__version__ = "0.2.0"

# 加载 .env（python-dotenv 为声明依赖；此前从未调用 load_dotenv，
# 复制 .env.example → .env 实际不生效）。从本文件目录向上查找 .env。
# override=False：真实环境变量（Tauri 壳 / CI / 测试注入）优先于 .env。
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:  # 极简安装无 dotenv 时不致命
    pass
