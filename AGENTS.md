# StrategyForge 开发备忘

## 打包安装包流程（重要！）

StrategyForge 使用 **Tauri v2 + PyInstaller + NSIS** 打包桌面安装包。**绝对不允许用 zip/7z/自解压之类的野路子替代。**

### 步骤

```powershell
# 1. 构建后端 exe
python -m PyInstaller strategy-forge-backend.spec --noconfirm

# 2. 同步后端到 Tauri resources
#    注意：data/ 目录须显式创建（干净检出时不存在，Copy-Item 不会建目录）；
#    classic_names.txt 必须拷到 exe 同级 data/ 下——frozen 模式 __file__^4
#    解析为 exe 同级目录，spec 打进 _internal 的副本运行期读不到（死副本）。
$res = "apps\strategy-forge\src-tauri\resources\strategy-forge-backend"
Remove-Item "$res\_internal","$res\strategy-forge-backend.exe" -Recurse -Force -ErrorAction SilentlyContinue
Copy-Item "dist\strategy-forge-backend\strategy-forge-backend.exe","dist\strategy-forge-backend\_internal" -Destination $res -Recurse -Force
New-Item -ItemType Directory -Force -Path "$res\data\rule","$res\data\custom_dict" | Out-Null
Copy-Item "data\rule\rules.json" -Destination "$res\data\rule\rules.json" -Force
Copy-Item "data\rule\domain_prompts.json" -Destination "$res\data\rule\domain_prompts.json" -Force
Copy-Item "data\rule\entity_alias.json" -Destination "$res\data\rule\entity_alias.json" -Force
Copy-Item "data\rule\layer3_config.yaml" -Destination "$res\data\rule\layer3_config.yaml" -Force
Copy-Item "data\custom_dict\classic_names.txt" -Destination "$res\data\custom_dict\classic_names.txt" -Force

# 3. 构建前端 + Tauri + NSIS 安装包
cd apps\strategy-forge
npx tauri build --bundles nsis

# 4. 复制安装包到 release 目录
Copy-Item "apps\strategy-forge\src-tauri\target\release\bundle\nsis\StrategyForge_*_x64-setup.exe" -Destination "release\StrategyForge_Setup.exe" -Force
```

### 架构

```
安装目录 (C:\Program Files\StrategyForge):
├── StrategyForge.exe              ← Tauri 原生壳 (系统托盘、后台常驻)
├── strategy-forge-backend\
│   ├── strategy-forge-backend.exe ← PyInstaller 后端 (FastAPI + uvicorn)
│   ├── _internal\                 ← Python 运行时依赖
│   └── data\rule\rules.json      ← 内置规则包
└── (前端内嵌在 Tauri WebView，不暴露文件)

运行期数据: %LOCALAPPDATA%\StrategyForge\data\  (Kuzu图数据库 + sqlite-vec向量库 + SQLite会话)
```

### 关键约定

- 前端 `API_BASE` 按 Vite 构建模式切换（`import.meta.env.DEV`）：dev 用相对路径 `/api/forge`（vite dev 代理转发到 `http://127.0.0.1:8000`），生产构建用绝对地址 `http://127.0.0.1:8000`（Tauri WebView / 独立部署）
- 后端启动端口固定 `127.0.0.1:8000`；入口 `main.py serve` 内置**端口守卫**（`ensure_port_available`）：同版本健康后端在听→复用退出；旧版/无响应残留后端→定向清除监听进程后启动；异类占用→报错退出。杜绝 Windows SO_REUSEADDR 静默双绑定（僵尸后端轮转接请求/Kuzu 双开写损坏）。开发时勿绕过入口直接 `uvicorn strategy_forge.api:app` 起服务
- `.env` 由 `strategy_forge/__init__.py` 的 `load_dotenv()` 自动加载（不覆盖真实环境变量）；模板见 `.env.example`
- CI（`.github/workflows/ci.yml`）：pytest 离线基线（`-m "not llm"` 排除需 LM Studio 的功能测试）+ ruff bug 类门禁（高信号子集，全量风格规则见 pyproject）
- 正式发布路径：推送 `v*` tag（如 `git tag v0.2.0; git push origin v0.2.0`）触发 `release.yml`——Windows CI 自动构建 AVX2/BMI2 优化后端 + NSIS 安装包，创建**草稿 Release** 并上传 `StrategyForge_Setup.exe`，人工验证后手动发布
- 规则包路径：Tauri 通过 `FORGE_RULE_DIR` 指向安装目录，开发模式使用 `data/rule/`
- 不要修改 `src-tauri/src/main.rs` 中的端口/路径逻辑
- PyInstaller spec 中 `console=False`（GUI 模式，无黑窗）

### 测试模型

- 本地 LM Studio: `google/gemma-4-12b` (主推) / `qwen3.5-2b` (轻量验证)
- 环境变量: `FORGE_PROVIDER=lmstudio`, `FORGE_LLM_MODEL=...`
- 嵌入模型: `text-embedding-embeddinggemma-300m-qat`
