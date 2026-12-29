"""第二轮深度审查（区7 算法核心基建）修复回归测试。

覆盖四项修复：
1. physics_module 扩散专用空间哈希（3σ cell 标定）——N>150 哈希路径与
   N≤150 暴力路径数值一致（旧版共用碰撞哈希 cell=2·max_r，高斯核被
   邻域截断，大半径实体欠平滑且阈值两侧发散）。
2. build_module_chain 与 PipelineEngine.run 语义对齐——order 去重、
   IS_FINALIZER 排末尾、pipeline.conditionals 运行时条件执行（fail-closed）。
   生产路径（simulator）直接迭代 build_module_chain 的列表、绕过 run()，
   旧版这些语义在生产为死代码。
3. rule_templates._apply_inheritance 拓扑排序——多级继承 A←B←C 不再
   因加载序漏并祖父域配置。
4. llm_client 思考参数拒绝学习跨实例持久（见 test_llm_client_retry.py）。
"""
import numpy as np

from strategy_forge.algorithms.base import AlgorithmModule, ModuleContext, SpatialState
from strategy_forge.algorithms.module_utils import _ConditionalModule, build_module_chain
from strategy_forge.algorithms.physics_module import (
    PhysicsModule,
    _build_diffusion_hash,
)

# ── 1. 扩散空间哈希 ──


def _make_diffusion_ctx(n: int, seed: int = 42) -> ModuleContext:
    rng = np.random.default_rng(seed)
    sp = SpatialState()
    sp.positions = rng.uniform(0, 100, (n, 3))
    sp.radii = rng.uniform(0.5, 3.0, n)
    ctx = ModuleContext(round_number=1)
    ctx.arrays = {"pollution": rng.uniform(0, 100, n)}
    ctx.diffusion_fields = ["pollution"]
    ctx.spatial = sp
    return ctx


def _brute_force_diffusion(original: np.ndarray, sp: SpatialState,
                           rate: float, sigma_scale: float) -> np.ndarray:
    """N≤150 暴力路径的同款单步扩散（参考实现）。"""
    p, r = sp.positions, sp.radii
    n = len(p)
    new_arr = original.copy()
    for i in range(n):
        j = np.array([k for k in range(n) if k != i])
        dvec = p[j] - p[i]
        sqdist = np.sum(dvec * dvec, axis=1)
        sigma2 = (r[i] * sigma_scale) ** 2
        w = np.exp(-sqdist / (sigma2 + 1e-6))
        w_sum = w.sum()
        if w_sum > 1e-9:  # 与 _step_diffusion 同款守卫（孤立实体 0/0 噪声）
            new_arr[i] += rate * np.sum((original[j] - original[i]) * w) / w_sum
    return new_arr


def test_diffusion_hash_path_matches_brute_force():
    """N=160 > 150 走哈希路径：与暴力路径一致到浮点噪声级。

    旧版共用碰撞哈希（cell=2·max_r≈2~6）时，3×3×3 邻域外的高斯权重
    （σ=3·r_i 最大达 9）被整体截断，本测试会显著超差。"""
    rate, sigma_scale = 0.3, 3.0
    ctx = _make_diffusion_ctx(160)
    original = ctx.arrays["pollution"].copy()
    mod = PhysicsModule()
    mod.configure({"subsystems": ["diffusion"], "diffusion_rate": rate,
                   "diffusion_sigma_scale": sigma_scale})
    mod._step_diffusion(ctx)
    expected = _brute_force_diffusion(original, ctx.spatial, rate, sigma_scale)
    # 实测：旧版碰撞哈希路径差 ~26.3（高斯核被 2·max_r 邻域截断）；
    # 新 3σ cell 路径差 ~2e-4（exp(-9) 截断级），阈值留两个数量级余量
    assert np.max(np.abs(ctx.arrays["pollution"] - expected)) < 1e-3


def test_diffusion_hash_cell_size_covers_3sigma():
    """cell_size 标定：≥ 3σ_max；σ_scale 小时退化为碰撞哈希尺寸（2·max_r
    已覆盖 3σ，无需更大 cell）。"""
    r = np.array([1.0, 2.0, 3.0])
    p = np.zeros((3, 3))
    _, cell = _build_diffusion_hash(p, r, 3.0)
    assert cell >= 3 * 3.0 * 3.0
    _, cell_small = _build_diffusion_hash(p, r, 0.5)
    assert cell_small >= 2 * 3.0


# ── 2. build_module_chain 语义对齐 ──


class _FakeRuleEngine:
    def __init__(self, pack):
        self.pack = pack


def _fake_pack(order: list, conditionals: dict | None = None) -> dict:
    return {
        "metrics": ["pop"],
        "modules": {
            "pipeline": {"order": order, "conditionals": conditionals or {}},
            "ode_engine": {"params": {}},
            "physics_engine": {"subsystems": []},
            "finite_state_machine": {"default_state": "idle", "transition_rules": []},
        },
    }


def test_build_module_chain_dedup_and_finalizer_order():
    """order 重复名去重 + IS_FINALIZER（ode/physics）排末尾。"""
    re_ = _FakeRuleEngine(_fake_pack(
        ["ode_engine", "finite_state_machine", "physics_engine", "ode_engine"]))
    names = [m.name for m in build_module_chain(re_)]
    assert names == ["finite_state_machine", "ode_engine", "physics_engine"]


def test_build_module_chain_wraps_conditionals():
    """conditionals 命中的模块被 _ConditionalModule 包装（运行时按 ctx 决定）。"""
    re_ = _FakeRuleEngine(_fake_pack(
        ["finite_state_machine", "ode_engine", "physics_engine"],
        {"execute_finite_state_machine": "enable_fsm == true"}))
    chain = build_module_chain(re_)
    assert isinstance(chain[0], _ConditionalModule)
    assert chain[0].name == "finite_state_machine"
    assert not isinstance(chain[1], _ConditionalModule)


def test_conditional_module_wrapper_fail_closed():
    """包装器：条件假/畸形条件 → 跳过内层模块（fail-closed，对齐
    PipelineEngine._eval_cond 语义）；条件真 → 正常执行。"""

    class _Stub(AlgorithmModule):
        def __init__(self):
            self.calls = 0

        @property
        def name(self) -> str:
            return "stub"

        @property
        def description(self) -> str:
            return "stub"

        def execute(self, ctx: ModuleContext) -> ModuleContext:
            self.calls += 1
            return ctx

    ctx = ModuleContext(round_number=1)
    ctx.metadata["flag"] = False
    stub = _Stub()
    _ConditionalModule(stub, "flag == true").execute(ctx)
    assert stub.calls == 0, "条件假 → 跳过"
    ctx.metadata["flag"] = True
    _ConditionalModule(stub, "flag == true").execute(ctx)
    assert stub.calls == 1, "条件真 → 执行"

    stub2 = _Stub()
    _ConditionalModule(stub2, "garbage condition").execute(ModuleContext())
    assert stub2.calls == 0, "畸形条件 fail-closed → 跳过"


# ── 3. 多级继承拓扑排序 ──


def test_inheritance_multilevel_topological():
    """A←B←C 且缓存序 A 在前：A 必须拿到 C 的规则（旧版按加载序漏并）。"""
    import strategy_forge.core.rule_templates as rt
    saved = dict(rt._RULE_CACHE)
    try:
        rt._RULE_CACHE.clear()
        rt._RULE_CACHE["A"] = {"name": "A", "inherited_from": ["B"], "own": 1}
        rt._RULE_CACHE["B"] = {"name": "B", "inherited_from": ["C"], "mid": 2}
        rt._RULE_CACHE["C"] = {"name": "C", "leaf": 3}
        rt._apply_inheritance()
        a = rt._RULE_CACHE["A"]
        assert a["leaf"] == 3, "祖父域 C 的配置必须并入 A"
        assert a["mid"] == 2
        assert a["own"] == 1, "子域自身配置覆盖祖先"
        assert "inherited_from" not in a
    finally:
        rt._RULE_CACHE.clear()
        rt._RULE_CACHE.update(saved)


def test_inheritance_cycle_terminates():
    """继承环 A←B、B←A：告警后按原序尽力合并，不死循环、不抛异常。"""
    import strategy_forge.core.rule_templates as rt
    saved = dict(rt._RULE_CACHE)
    try:
        rt._RULE_CACHE.clear()
        rt._RULE_CACHE["A"] = {"name": "A", "inherited_from": ["B"], "a_key": 1}
        rt._RULE_CACHE["B"] = {"name": "B", "inherited_from": ["A"], "b_key": 2}
        rt._apply_inheritance()
        assert rt._RULE_CACHE["A"].get("a_key") == 1
        assert rt._RULE_CACHE["A"].get("b_key") == 2
    finally:
        rt._RULE_CACHE.clear()
        rt._RULE_CACHE.update(saved)
