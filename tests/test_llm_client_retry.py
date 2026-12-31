"""llm_client 失败处理策略的离线测试（httpx.MockTransport，无真实网络）。

背景（2026-12 Strata 推理引擎 502 事故）：推理模型的思考（reasoning）占满
max_tokens 输出预算 → 引擎返回 structured_output_failed（502，finish_reason=length）。
旧客户端将其当作瞬态 5xx 盲目退避重试：同参重试必败，每次重试都重新思考直至
预算耗尽（实测单次 ~8s、0 输出，一个逻辑请求浪费 4 倍算力），且退避睡眠占用
全局并发信号量槽位，阻塞其他所有请求（mc=2 时全场停摆）。

对应三层修复：
1. chat_json 默认注入关思考参数 chat_template_kwargs.enable_thinking=false；
   引擎不识别（400 Unrecognized argument）→ 剥离重试一次并学习不再注入
2. structured_output_failed → 倍增输出预算重试（上限 2 次），不做盲目退避；
   耗尽后抛 LLMResponseError（带引擎消息与最终预算）
3. 并发信号量按单次请求粒度持有——退避睡眠不占槽位
"""
import asyncio
import json

import httpx
import pytest

from strategy_forge.core import llm_client as llm_mod
from strategy_forge.core.llm_client import (
    DeductionLLMClient,
    LLMResponseError,
    Message,
)


def _structured_502() -> httpx.Response:
    """Strata 实测错误体：结构化输出被 max_tokens 截断。"""
    return httpx.Response(502, json={
        "error": {
            "type": "structured_output_failed",
            "code": "structured_output_failed",
            "message": ("structured output was incomplete "
                        "(finish_reason=length); increase the output budget"),
        }
    })


def _ok_response() -> httpx.Response:
    return httpx.Response(200, json={
        "choices": [{
            "message": {"role": "assistant", "content": '{"entities": []}'},
            "finish_reason": "stop",
        }],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
    })


def _make_client(handler) -> DeductionLLMClient:
    """构造使用 MockTransport 的客户端（跳过真实网络与 _ensure_client）。"""
    client = DeductionLLMClient(api_base="http://fake.local/v1",
                                api_key="k", model="m")
    client._http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return client


@pytest.fixture(autouse=True)
def _clear_thinking_rejection():
    """思考参数拒绝学习现为模块级（按 (api_base, model) 键控、跨实例持久）——
    测试间必须清空，避免污染。"""
    llm_mod._rejected_thinking_params.clear()
    yield
    llm_mod._rejected_thinking_params.clear()


@pytest.fixture
def sleeps(monkeypatch):
    """拦截 asyncio.sleep 并记录（预算升级/参数剥离路径不应触发退避睡眠）。"""
    calls: list[float] = []

    async def _fake(d):
        calls.append(d)

    monkeypatch.setattr(asyncio, "sleep", _fake)
    return calls


# ── 修复 2：structured_output_failed → 预算倍增，不盲目退避 ──

async def test_structured_failed_escalates_budget(sleeps):
    seen: list[dict] = []

    def handler(request):
        seen.append(json.loads(request.content))
        return _structured_502() if len(seen) == 1 else _ok_response()

    client = _make_client(handler)
    resp = await client.chat_json([Message(role="user", content="x")],
                                  schema_name="l1_entities", max_tokens=1400)

    assert resp.content
    assert len(seen) == 2, "预算升级后一次成功，不得叠加盲目退避重试"
    assert seen[0]["max_tokens"] == 1400
    assert seen[1]["max_tokens"] == 2800, "按引擎提示倍增输出预算"
    assert sleeps == [], "预算升级重试不走退避睡眠"
    # 修复 1：结构化调用默认注入关思考参数
    assert seen[0].get("chat_template_kwargs") == {"enable_thinking": False}
    assert seen[1].get("chat_template_kwargs") == {"enable_thinking": False}


async def test_structured_failed_exhausts_then_raises(sleeps):
    seen: list[dict] = []

    def handler(request):
        seen.append(json.loads(request.content))
        return _structured_502()

    client = _make_client(handler)
    with pytest.raises(LLMResponseError) as ei:
        await client.chat_json([Message(role="user", content="x")],
                               schema_name="l1_entities", max_tokens=1000)

    assert len(seen) == 3, "1 次初始 + 2 次预算升级后止损（旧版还会追加盲目退避重试）"
    assert [p["max_tokens"] for p in seen] == [1000, 2000, 4000]
    assert sleeps == []
    assert "structured output" in str(ei.value).lower()


async def test_structured_failed_format_error_no_escalation(sleeps):
    """解析错误位置远低于预算 = 格式错误（非截断）→ 不倍增预算，快速失败。

    2026-12 E2E 实测：env_impact 提示词示例带前导 +（非法 JSON）→ 模型照抄 →
    引擎 "Expecting value: line 1 column 10 (char 9)"（502）。旧逻辑误判为截断，
    100→200→400 三次倍增全败（错误与长度无关），白白浪费 2 次调用。
    """
    seen: list[dict] = []

    def handler(request):
        seen.append(json.loads(request.content))
        return httpx.Response(502, json={"error": {
            "type": "structured_output_failed",
            "code": "structured_output_failed",
            "message": ("model did not return valid JSON: "
                        "Expecting value: line 1 column 10 (char 9)")}})

    client = _make_client(handler)
    with pytest.raises(LLMResponseError) as ei:
        await client.chat_json([Message(role="user", content="x")],
                               schema_name="env_impact", max_tokens=100)

    assert len(seen) == 1, "格式错误不得触发预算倍增重试"
    assert "char 9" in str(ei.value) and "格式非法" in str(ei.value)
    assert sleeps == []


async def test_structured_failed_late_position_still_escalates(sleeps):
    """解析位置 ≥ 预算（或无位置信息）仍按截断处理倍增——保持 502 思考预算修复。"""
    seen: list[dict] = []

    def handler(request):
        seen.append(json.loads(request.content))
        if len(seen) == 1:
            return httpx.Response(502, json={"error": {
                "type": "structured_output_failed",
                "code": "structured_output_failed",
                "message": ("model did not return valid JSON: "
                            "Expecting ',' delimiter: line 1 column 1136 (char 1135)")}})
        return _ok_response()

    client = _make_client(handler)
    resp = await client.chat_json([Message(role="user", content="x")],
                                  schema_name="l2_agents", max_tokens=1000)
    assert resp.content
    assert len(seen) == 2 and seen[1]["max_tokens"] == 2000, \
        "char 1135 ≥ 预算 1000 → 疑似截断，正常倍增"


async def test_transient_503_still_backoffs(sleeps):
    """普通瞬态 5xx 的指数退避重试行为保持不变。"""
    seen: list[dict] = []

    def handler(request):
        seen.append(json.loads(request.content))
        if len(seen) == 1:
            return httpx.Response(503, json={"error": {"message": "service unavailable"}})
        return _ok_response()

    client = _make_client(handler)
    resp = await client.chat([Message(role="user", content="x")], max_tokens=500)

    assert resp.content
    assert len(seen) == 2
    assert seen[0] == seen[1], "瞬态错误按相同参数重试"
    assert len(sleeps) == 1 and sleeps[0] > 0
    assert "chat_template_kwargs" not in seen[0], \
        "plain chat 不注入关思考参数（保留思考质量）"


# ── 修复 1：关思考参数注入 + 400 剥离学习 ──

async def test_400_thinking_param_stripped_and_remembered():
    seen: list[dict] = []

    def handler(request):
        seen.append(json.loads(request.content))
        if len(seen) == 1:
            return httpx.Response(400, json={"error": {
                "message": "Unrecognized request argument supplied: chat_template_kwargs",
                "type": "invalid_request_error"}})
        return _ok_response()

    client = _make_client(handler)
    await client.chat_json([Message(role="user", content="x")],
                           schema_name="l1_entities", max_tokens=800)
    await client.chat_json([Message(role="user", content="x")],
                           schema_name="l1_entities", max_tokens=800)

    assert len(seen) == 3, "首次 400 后剥离重试一次；第二次调用不应再触发 400"
    assert "chat_template_kwargs" in seen[0], "首次注入关思考参数"
    assert "chat_template_kwargs" not in seen[1], "400 → 剥离后重试"
    assert "chat_template_kwargs" not in seen[2], "已学习：后续调用不再注入"
    assert client._thinking_rejected is True


async def test_thinking_rejection_persists_across_instances():
    """P3 修复回归：拒绝学习为模块级（按 (api_base, model) 键控）——
    生产路径每轮新建临时 client，旧版实例级标志跨实例失效，
    不识别参数的引擎每轮白吃一个 400。新实例（同配置）不得再注入；
    不同 model 键控隔离，不受影响。"""
    seen1: list[dict] = []

    def handler_400_then_ok(request):
        seen1.append(json.loads(request.content))
        if len(seen1) == 1:
            return httpx.Response(400, json={"error": {
                "message": "Unrecognized request argument supplied: chat_template_kwargs",
                "type": "invalid_request_error"}})
        return _ok_response()

    c1 = _make_client(handler_400_then_ok)
    await c1.chat_json([Message(role="user", content="x")],
                       schema_name="l1_entities", max_tokens=800)
    assert c1._thinking_rejected is True

    # 新实例（同 api_base+model）：模拟"下一轮新建的临时 client"
    seen2: list[dict] = []

    def handler_ok(request):
        seen2.append(json.loads(request.content))
        return _ok_response()

    c2 = _make_client(handler_ok)
    await c2.chat_json([Message(role="user", content="x")],
                       schema_name="l1_entities", max_tokens=800)
    assert len(seen2) == 1 and "chat_template_kwargs" not in seen2[0], \
        "跨实例记忆：新 client 不再注入被拒参数"

    # 不同 model（同 api_base）：键控隔离，仍正常注入
    seen3: list[dict] = []

    def handler_ok3(request):
        seen3.append(json.loads(request.content))
        return _ok_response()

    c3 = DeductionLLMClient(api_base="http://fake.local/v1",
                            api_key="k", model="other-model")
    c3._http = httpx.AsyncClient(transport=httpx.MockTransport(handler_ok3))
    await c3.chat_json([Message(role="user", content="x")],
                       schema_name="l1_entities", max_tokens=800)
    assert len(seen3) == 1 and "chat_template_kwargs" in seen3[0], "不同模型键控隔离"


async def test_structured_thinking_knob_disables_injection(monkeypatch):
    """FORGE_LLM_STRUCTURED_THINKING=1 时不注入关思考参数。"""
    seen: list[dict] = []

    def handler(request):
        seen.append(json.loads(request.content))
        return _ok_response()

    monkeypatch.setattr(llm_mod.config, "deduction_llm_structured_thinking", True)
    client = _make_client(handler)
    await client.chat_json([Message(role="user", content="x")],
                           schema_name="l1_entities", max_tokens=800)
    assert "chat_template_kwargs" not in seen[0]


# ── 修复 3：退避睡眠不占用并发槽位 ──

async def test_backoff_sleep_does_not_hold_slot(monkeypatch):
    """旧版 chat() 全程持有全局信号量：重试退避睡眠占槽，mc=1 时阻塞其他请求。
    现信号量仅在 HTTP 请求期间持有——A 退避睡眠时 B 必须能立即通过。"""
    seen: list[dict] = []
    started = asyncio.Event()
    release = asyncio.Event()

    def handler(request):
        seen.append(json.loads(request.content))
        if len(seen) == 1:
            return httpx.Response(503, json={"error": {"message": "busy"}})
        return _ok_response()

    async def _fake_sleep(_d):
        started.set()
        await release.wait()

    monkeypatch.setattr(asyncio, "sleep", _fake_sleep)
    monkeypatch.setattr(llm_mod, "_global_sem", asyncio.Semaphore(1))

    client = _make_client(handler)

    task_a = asyncio.create_task(
        client.chat([Message(role="user", content="A")], max_tokens=10))
    await asyncio.wait_for(started.wait(), timeout=2.0)  # A 已进入退避睡眠
    task_b = asyncio.create_task(
        client.chat([Message(role="user", content="B")], max_tokens=10))
    # 若信号量仍被 A 的睡眠持有，B 将阻塞在此处直至超时
    await asyncio.wait_for(task_b, timeout=2.0)
    release.set()
    await asyncio.wait_for(task_a, timeout=2.0)

    assert len(seen) == 3, "A 两次请求（首次 503 + 重试）+ B 一次请求"


# ── 深度思考开关（UI → registry.deep_thinking → chat() 注入）──

async def test_deep_thinking_off_injects_plain_calls(monkeypatch):
    """开关关闭时 plain 调用（决策/叙事）注入关思考参数；非推理模型为无害 no-op。"""
    seen: list[dict] = []

    def handler(request):
        seen.append(json.loads(request.content))
        return _ok_response()

    monkeypatch.setitem(llm_mod._reg._data, "deep_thinking", None)  # 强制走 config 回退
    monkeypatch.setattr(llm_mod.config, "deduction_llm_deep_thinking", False)
    client = _make_client(handler)
    await client.chat([Message(role="user", content="x")], max_tokens=500)
    assert seen[0].get("chat_template_kwargs") == {"enable_thinking": False}


async def test_deep_thinking_on_is_current_behavior(monkeypatch):
    """开关开（默认）：plain 调用不注入，保留思考质量。"""
    seen: list[dict] = []

    def handler(request):
        seen.append(json.loads(request.content))
        return _ok_response()

    monkeypatch.setitem(llm_mod._reg._data, "deep_thinking", None)
    monkeypatch.setattr(llm_mod.config, "deduction_llm_deep_thinking", True)
    client = _make_client(handler)
    await client.chat([Message(role="user", content="x")], max_tokens=500)
    assert "chat_template_kwargs" not in seen[0]


async def test_deep_thinking_toggle_does_not_touch_structured(monkeypatch):
    """结构化调用不受深度思考开关影响——恒快速模式（bug 修复不变量）。"""
    seen: list[dict] = []

    def handler(request):
        seen.append(json.loads(request.content))
        return _ok_response()

    monkeypatch.setitem(llm_mod._reg._data, "deep_thinking", None)
    monkeypatch.setattr(llm_mod.config, "deduction_llm_deep_thinking", True)
    client = _make_client(handler)
    await client.chat_json([Message(role="user", content="x")],
                           schema_name="l1_entities", max_tokens=800)
    assert seen[0].get("chat_template_kwargs") == {"enable_thinking": False}


# ── 辅助微调用 thinking=False 强制关思考（反思/ToM/纠错/回溯通道）──

async def test_thinking_false_forces_off_even_when_knob_on(monkeypatch):
    """全局开关开（质量优先默认）时，显式 thinking=False 仍注入关思考——
    反思/ToM 等 ≤300 字护栏微调用不陪跑 CoT 时延。"""
    seen: list[dict] = []

    def handler(request):
        seen.append(json.loads(request.content))
        return _ok_response()

    monkeypatch.setitem(llm_mod._reg._data, "deep_thinking", True)
    client = _make_client(handler)
    await client.chat([Message(role="user", content="x")],
                      max_tokens=80, thinking=False)
    assert seen[0].get("chat_template_kwargs") == {"enable_thinking": False}


async def test_thinking_none_respects_knob_on(monkeypatch):
    """thinking=None（默认）+ 开关开：不注入——叙事等用户可见内容保留思考。"""
    seen: list[dict] = []

    def handler(request):
        seen.append(json.loads(request.content))
        return _ok_response()

    monkeypatch.setitem(llm_mod._reg._data, "deep_thinking", True)
    client = _make_client(handler)
    await client.chat([Message(role="user", content="x")], max_tokens=500)
    assert "chat_template_kwargs" not in seen[0]


async def test_thinking_false_respects_rejected_learning(monkeypatch):
    """引擎拒绝关思考参数（400 已学习）时不再注入——与全局开关同一护栏。"""
    seen: list[dict] = []

    def handler(request):
        seen.append(json.loads(request.content))
        return _ok_response()

    monkeypatch.setitem(llm_mod._reg._data, "deep_thinking", True)
    client = _make_client(handler)
    # 学习记录为模块级字典（按 (api_base, model) 键控，跨实例持久）
    monkeypatch.setitem(llm_mod._rejected_thinking_params,
                        (client.api_base, client.model), True)
    await client.chat([Message(role="user", content="x")],
                      max_tokens=80, thinking=False)
    assert "chat_template_kwargs" not in seen[0]


# ── 2026-12 Strata 400 事故：response_format 根必须为 object ──
# Strata/OpenAI 等引擎拒绝根非 object 的 response_format schema（400
# "response_format schema must accept only JSON objects at its root"）。
# 事故根因：strategy_candidates 根为 array → 全部决策调用被拒 → 全场静默
# 回退 observe（0.0s/次，UI 零痕迹）。

def test_all_json_schemas_root_object():
    """回归护栏：全部预置 schema 根必须为 object（引擎硬要求，array 根即 400）。"""
    bad = {k: v.get("type") for k, v in llm_mod._JSON_SCHEMAS.items()
           if v.get("type") != "object"}
    assert not bad, f"schema 根非 object（Strata/OpenAI 会 400 拒绝）: {bad}"


def test_strategy_candidates_schema_shape():
    """strategy_candidates：object 根 + actions 数组（提示词与解析器同此形状）。"""
    s = llm_mod._JSON_SCHEMAS["strategy_candidates"]
    assert s["type"] == "object"
    assert s["required"] == ["actions"]
    actions = s["properties"]["actions"]
    assert actions["type"] == "array"
    item = actions["items"]
    assert "action" in item["properties"] and item["required"] == ["action"]


async def test_non_retryable_4xx_raises_with_body_detail():
    """不可重试 4xx 必须携带引擎拒绝原因（error body）再抛。

    旧版 raise_for_status 只留 "Client error '400 Bad Request'"——400 事故中
    排查只能重发原始 HTTP 才能看到根因。
    """
    def handler(request):
        return httpx.Response(400, json={"error": {
            "type": "invalid_request_error",
            "message": ("response_format schema must accept only JSON objects "
                        "at its root")}})

    client = _make_client(handler)
    with pytest.raises(LLMResponseError) as ei:
        await client.chat([Message(role="user", content="x")], max_tokens=100)
    assert "400" in str(ei.value)
    assert "JSON objects at its root" in str(ei.value)


# ── 预算升级只升不降 + 信号量按 mc 重建（2026-12 深度审查批次④） ──

async def test_budget_escalation_above_cap_keeps_doubling(sleeps):
    """mt>=CAP 时旧版 min(CAP, mt*2) 恒等于 CAP（同预算原地重试必败）。

    修复后：mt>=CAP 继续倍增（16384→32768），升级名额不再空烧。
    """
    seen: list[dict] = []

    def handler(request):
        seen.append(json.loads(request.content))
        return _structured_502()

    client = _make_client(handler)
    with pytest.raises(LLMResponseError):
        await client.chat_json([Message(role="user", content="x")],
                               schema_name="l1_entities",
                               max_tokens=client._BUDGET_ESCALATION_CAP)

    assert [p["max_tokens"] for p in seen] == [16384, 32768, 65536], \
        "达到上限后仍须继续倍增，不得原地重复同预算"
    assert sleeps == []


def test_global_sem_rebuilds_on_mc_change(monkeypatch):
    """max_concurrent 变化时信号量重建——旧版创建后永不重建，
    UI 改并发配置后旧上限继续生效（改大无效/改小不生效）。"""
    monkeypatch.setattr(llm_mod, "_global_sem", None)
    monkeypatch.setattr(llm_mod, "_global_sem_mc", 0)
    monkeypatch.setitem(llm_mod._reg._data, "max_concurrent", 2)

    sem1 = llm_mod._ensure_global_sem()
    assert sem1._value == 2

    monkeypatch.setitem(llm_mod._reg._data, "max_concurrent", 5)
    sem2 = llm_mod._ensure_global_sem()
    assert sem2 is not sem1, "mc 变化必须重建信号量"
    assert sem2._value == 5

    sem3 = llm_mod._ensure_global_sem()
    assert sem3 is sem2, "mc 未变化时复用同一信号量"
