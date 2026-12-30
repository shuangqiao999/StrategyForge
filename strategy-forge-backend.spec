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
# numba/llvmlite：仅收集运行期模块，剔除测试树。numba.tests（232 模块）会经
# numba.tests.support 拖入 pytest/_pytest/coverage/greenlet/psutil 整条开发链
# （PYZ 死重数 MB）；numba.cuda.tests/numba.testing/llvmlite.tests 同理。
# numba.cuda 主体保留（体积小，且避免触碰 numba 的 target 注册机制）。
_NUMBA_TEST_PREFIXES = ("numba.tests", "numba.testing", "numba.cuda.tests")
hiddenimports += [
    m for m in collect_submodules('numba')
    if not m.startswith(_NUMBA_TEST_PREFIXES)
]
hiddenimports += [
    m for m in collect_submodules('llvmlite')
    if not m.startswith('llvmlite.tests')
]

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
        # ── 2026-12-30 依赖审查：静态分析拖入、运行期从不执行的死重 ──
        # sse-starlette：全库零引用（SSE 走 StreamingResponse），hiddenimports 亦删。
        'sse_starlette',
        # mypy/ast_serialize：仅被 pydantic.mypy（mypy 插件入口）静态导入，运行期
        # 永不加载；ast_serialize 是 mypy 的 AST 序列化绑定（.pyd ~2.5MB）。
        'mypy',
        'ast_serialize',
        # networkx/sympy/mpmath：唯一入口是 kuzu.query_result 的 TYPE_CHECKING
        # 注解 + get_as_networkx() 方法内惰性导入（本项目从不调用），xref 证实
        # 无其他运行期引用。
        'networkx',
        'sympy',
        'mpmath',
        # pytest/_pytest/py：开发期测试框架，运行期零引用（原经 numba.tests
        # 测试树拖入，上方已过滤 collect_submodules，此处兜底）。
        'pytest',
        '_pytest',
        'py',
        # cryptography/OpenSSL/pyopenssl：requests 2.34 仅在 stdlib ssl 缺 SNI
        # 时才注入 pyopenssl（requests/__init__ 的 try 块 + help.py），Python 3.11
        # 的 ssl.HAS_SNI 恒为 True → 此路径永久死代码；本部署 LLM/嵌入均走
        # http/127.0.0.1，HTTPS 能力由 stdlib _ssl.pyd（保留）提供。~10MB。
        'cryptography',
        'OpenSSL',
        'urllib3.contrib.pyopenssl',
        # pywin32 家族：唯一运行期入口是 numba.misc.appdirs / pkg_resources.
        # _vendor.appdirs 的 try-import（ImportError 即回退 ctypes，已核源码
        # L505-518）+ logging.handlers.NTEventLogHandler（永不实例化）+
        # setuptools msvccompiler（构建期死代码）。Pythonwin/mfc140u.dll ~6.8MB。
        'win32com',
        'pywin',
        'Pythonwin',
        'win32api',
        'win32core',
        'win32con',
        'pywintypes',
        'pythoncom',
        'win32evtlog',
        'win32evtlogutil',
        'win32trace',
        'win32traceutil',
        'win32gui',
        'win32ui',
        'win32pdh',
        'win32process',
        'win32security',
        'win32service',
        'win32timezone',
        'win32wnet',
        'win32clipboard',
        'win32console',
        'win32event',
        'win32file',
        'win32pipe',
        # jieba.lac_small：仅当 paddle 安装时经 _compat 惰性加载（paddle 未打包，
        # check_paddle_install 恒 False），模型数据 13MB 死重；数据文件在下方
        # a.datas 过滤中剔除，此处排除模块本体。
        'jieba.lac_small',
    ],
    noarchive=False,
)

# jieba 随 wheel 附带 LAC/TF-IDF 模型数据（lac_small ~13MB + analyse/idf.txt
# ~6.2MB），但本项目只用核心分词（cut/cut_for_search，dict.txt）+ posseg（实体
# 提取，tokenizer 消费）+ finalseg（__init__ 顶层导入）。lac_small 仅当 paddle
# 安装时才惰性加载（paddle 未打包），analyse 全库零引用——这两组数据是纯死重，
# 从 COLLECT 剔除（excludes 只能去模块，数据文件须在此过滤 a.datas）。
def _jieba_dead_data(entry) -> bool:
    dest = str(entry[0]).replace("\\", "/")
    return dest.startswith("jieba/lac_small") or dest.startswith("jieba/analyse")

_before = len(a.datas)
a.datas = [x for x in a.datas if not _jieba_dead_data(x)]
print(f"[spec] jieba 死数据过滤：{_before} -> {len(a.datas)} 条 datas "
      f"(剔除 {_before - len(a.datas)} 条)")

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
