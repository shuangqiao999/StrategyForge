# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec for StrategyForge backend (onedir)."""
from PyInstaller.utils.hooks import collect_data_files, collect_submodules

hiddenimports = []
hiddenimports += collect_submodules('strategy_forge')
hiddenimports += [
    'strategy_forge.engine.reporter',
    'kuzu',
    'sqlite_vec',
    'jieba',
    'starlette',
    'sse_starlette',
    'anyio',
    'h11',
    'httpcore',
    'PyPDF2',
    'docx',
    'fastapi',
    'pydantic',
    'httpx',
    'uvicorn.logging',
    'uvicorn.loops',
    'uvicorn.loops.auto',
    'uvicorn.protocols',
    'uvicorn.protocols.http',
    'uvicorn.protocols.http.auto',
    'uvicorn.protocols.websockets',
    'uvicorn.protocols.websockets.auto',
    'uvicorn.lifespan',
    'uvicorn.lifespan.on',
    'scipy.integrate',
    'scipy.integrate._ivp',
    'scipy.integrate._ivp.rk',
    'scipy.integrate._ivp.common',
    'numba',
    'numba.core',
    'numba.core.types',
    'numba.core.typing',
    # 注：numba>=0.62 已移除 numba.targets 兼容别名，显式列出会报
    # "Hidden import not found"（exit 1）；collect_submodules('numba')
    # 已覆盖全部实际模块。
    'llvmlite',
    'llvmlite.binding',
]
hiddenimports += collect_submodules('numba')
hiddenimports += collect_submodules('llvmlite')

# python-multipart：FastAPI Form/UploadFile 路由运行期必需。正常经
# starlette.formparsers 的（try/except 保护但字节码静态可见的）顶层导入
# 被拉进 bundle——但那是 starlette 内部实现细节，一旦其改为惰性导入，
# frozen 包会静默缺失（启动即崩，同 classic_names.txt 死副本教训）。
# 显式收集兜底；构建环境未装该包时跳过（pyproject 已声明依赖）。
for _mp in ("python_multipart", "multipart"):
    try:
        hiddenimports += collect_submodules(_mp)
    except ModuleNotFoundError:
        pass

a = Analysis(
    ['src/strategy_forge/main.py'],
    pathex=['src'],
    binaries=[],
    datas=[
        ('data/rule/rules.json', 'data/rule'),
        ('data/rule/domain_prompts.json', 'data/rule'),
        ('data/rule/entity_alias.json', 'data/rule'),
        ('data/rule/layer3_config.yaml', 'data/rule'),
        # 古文专用词典（tokenizer._ensure_classic_dict 消费）。
        # 注意：frozen 运行期 __file__^4 解析为 exe 同级目录而非 _internal，
        # 此副本是双保险；release.yml 另会显式拷到 exe 同级 data/ 下。
        ('data/custom_dict/classic_names.txt', 'data/custom_dict'),
        # sqlite-vec 的 vec0 扩展二进制（vec0.dll）：sqlite_vec.load() 经
        # loadable_path()（按包 __file__ 解析）加载——collect_data_files 把
        # 它放到 _internal/sqlite_vec/ 下与包同址，frozen 开发同一路径逻辑。
        *collect_data_files('sqlite_vec'),
    ],
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[
        'tkinter',
        'matplotlib',
        'pandas',
        # lancedb 已被 sqlite-vec 替换（hiddenimports 亦已移除）；pyarrow
        # 仅被 kuzu.query_result 的 TYPE_CHECKING 类型注解静态引用（运行期
        # 永不执行，xref 证实无其他运行期入口），静态分析仍拖入 ~77MB——
        # 显式排除。
        'lancedb',
        'pyarrow',
        'numpy.testing',
        'scipy.optimize',
        'scipy.optimize._highspy',
        'scipy.optimize._shgo_lib',
        'scipy.optimize._lsq',
        'scipy.optimize._trustregion_constr',
        'scipy.optimize._trlib',
        'scipy.sparse',
        'scipy.sparse.linalg',
        'scipy.sparse.csgraph',
        'scipy.linalg',
        'scipy.special',
        'scipy.stats',
        'scipy.stats._rcont',
        'scipy.stats._levy_stable',
        'scipy.ndimage',
        'scipy.interpolate',
        'scipy.fft',
        'scipy.fft._pocketfft',
        'scipy.spatial',
        'scipy.spatial.transform',
        'scipy.constants',
        'scipy._lib.pyprima',
        'scipy._lib.cobyqa',
        'scipy._lib._uarray',
        'scipy._lib.array_api_compat',
        'scipy._lib._array_api',
        'PIL',
        'torch',
        'torchvision',
        'transformers',
        'sklearn',
        'scikit-learn',
    ],
    noarchive=False,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name='strategy-forge-backend',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=True,
    upx_exclude=['VCRUNTIME140.dll', 'python3.dll', '*.pyd', 'llvmlite*.dll'],
    name='strategy-forge-backend',
)
