"""StrategyForge dev launcher — 开发模式热重载启动 API 服务。

注意：必须经统一入口 strategy_forge.main（内含端口守卫）启动，
不得直接 uvicorn.run("strategy_forge.api:app")——AGENTS.md 明令禁止
绕过守卫起服务：Windows SO_REUSEADDR 语义下绑定已占用端口不报错而是
静默共存（僵尸后端轮转接请求、新旧行为混杂、Kuzu 双开写损坏）。
main.py 入口注释亦明确"手动启动、脚本启动与竞态窗口都不经过 Tauri 壳，
守卫必须落在后端入口本身"。

用法：python run.py            # 等价 strategy-forge serve --reload
      python run.py --port 8001  # 透传额外参数给 serve 子命令
"""
import sys

from strategy_forge.main import main

if __name__ == "__main__":
    sys.argv = [sys.argv[0], "serve", "--reload", *sys.argv[1:]]
    main()
