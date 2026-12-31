"""Thin LLM adapter for the deduction engine — OpenAI-compatible API only.

Replaces the ~2800-line openakita.llm.client.LLMClient with a ~70-line wrapper.
Only implements what the deduction engine actually uses: chat().
"""
from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import random
import re
import time
from dataclasses import dataclass
from typing import Any

import httpx

from .config import config
from .providers import registry as _reg
from .token_counter import TokenStats

logger = logging.getLogger(__name__)

# 全局 LLM 并发信号量——所有 client.chat() 统一经过此锁，
# 确保全推演（图构建/分类器/智能体/模拟/优化器）的总并发 ≤ 界面配置值
_global_sem: asyncio.Semaphore | None = None
_global_sem_mc: int = 0  # 创建信号量时的 max_concurrent 值（变更检测用）


def _ensure_global_sem() -> asyncio.Semaphore:
    global _global_sem, _global_sem_mc
    mc = max(1, _reg.max_concurrent)
    # P1 修复：max_concurrent 变化时重建信号量——旧版创建后永不重建，
    # 用户在 UI 改并发配置后旧上限继续生效（改大无效/改小不生效）。
    # 在途请求短暂超出新上限可接受（旧槽位释放后自然收敛）。
    if _global_sem is None or _global_sem_mc != mc:
        _global_sem = asyncio.Semaphore(mc)
        _global_sem_mc = mc
    return _global_sem


# 模块级共享 httpx 连接池——按客户端配置（api_base/key/model/超时）键控。
# P2 修复：连接池泄漏——引擎在各阶段/每轮创建临时 DeductionLLMClient
# （entity_registry×5、book_ingest×2、orchestrator 领域检测、simulator
# 每轮多个）且从不 close：每个实例懒建自己的 AsyncClient，连接池随调用
# 无界累积。共享后同配置实例复用同一池，进程级存活（后端为常驻进程，
# 池数量以配置种数为上界，有界）。
_shared_http_pool: dict[tuple, httpx.AsyncClient] = {}

# 引擎"不识别思考控制参数"的学习记录——模块级、按 (api_base, model) 键控。
# P3 修复：旧版为实例属性，但生产路径每轮/每调用点新建临时 client
# （simulator 每轮、entity_registry×5、book_ingest×2、orchestrator），
# 标志跨实例失效——不识别 chat_template_kwargs/reasoning_effort 的引擎
# 每轮都要再白吃一个 400 往返。键控到端点+模型：不同引擎互不污染。
_rejected_thinking_params: dict[tuple[str, str], bool] = {}


@dataclass
class Message:
    """Minimal Message dataclass (replaces openakita.llm.types.Message)."""
    role: str
    content: str


@dataclass
class TextBlock:
    """Minimal TextBlock (replaces openakita.llm.types.TextBlock)."""
    text: str


class DeductionLLMResponse:
    """LLM response wrapper, compatible with the three parsing paths in _utils.extract_text()."""

    def __init__(self, content: str, token_stats: TokenStats | None = None):
        self.text = content
        self.content = content  # string path (simulator.py custom extract path)
        self.choices: list = []  # dict path
        self.token_stats = token_stats or TokenStats()

    def get(self, key: str, default=None):
        return getattr(self, key, default)


class LLMConnectionError(Exception):
    """LLM 连接/传输彻底失败（重试耗尽后抛出，含可读上下文）。"""

    def __init__(self, msg: str, endpoint: str = "",
                 retries: int = 0, cause: str = ""):
        super().__init__(msg)
        self.endpoint = endpoint
        self.retries = retries
        self.cause = cause


class LLMResponseError(Exception):
    """LLM 返回 HTTP 200 但响应体结构异常（缺 choices/message 等）。"""


def _extract_content(data: Any) -> str:
    """从 OpenAI 兼容响应体逐层提取 content；结构异常抛带响应片段的明确异常。

    - 网关返回 200+error 体（缺 choices/message）时，旧版直接下标
      `data["choices"][0]["message"]["content"]` 抛 KeyError 丢失上下文；
      现抛出带响应前 200 字的 LLMResponseError。
    - 推理型模型常见 content=null：返回空字符串，保持 -> str 类型契约
      （旧版透传 None → extract_text 返回 None，违反注解）。
    """
    if not isinstance(data, dict):
        raise LLMResponseError(f"LLM 响应不是 JSON 对象: {str(data)[:200]}")
    choices = data.get("choices")
    if not isinstance(choices, list) or not choices:
        raise LLMResponseError(
            f"LLM 响应缺少 choices（网关可能返回了错误体）: "
            f"{json.dumps(data, ensure_ascii=False)[:200]}")
    first = choices[0]
    msg = first.get("message") if isinstance(first, dict) else None
    if not isinstance(msg, dict):
        raise LLMResponseError(
            f"LLM 响应缺少 choices[0].message: "
            f"{json.dumps(data, ensure_ascii=False)[:200]}")
    content = msg.get("content")
    if content is None:
        # 推理型模型常返回 content=null（有效内容在 reasoning_content），
        # 返回空串保持类型契约，由上层按空输出处理
        return ""
    if isinstance(content, list):
        # 部分网关将 content 返回为块数组 [{"text": ...}, ...]
        parts = [b.get("text", "") for b in content
                 if isinstance(b, dict) and isinstance(b.get("text"), str)]
        content = "".join(parts)
    return str(content)


def _error_body(resp: httpx.Response) -> tuple[str, str]:
    """尽力解析 OpenAI 兼容错误体，返回 (error.code, error.message)。

    响应非 JSON / 结构不符时返回 ("", "")——调用方不得依赖 code 非空。
    """
    try:
        data = resp.json()
    except Exception:
        return "", ""
    if not isinstance(data, dict):
        return "", ""
    err = data.get("error")
    if isinstance(err, dict):
        code = err.get("code")
        return (str(code) if code is not None else "", str(err.get("message") or ""))
    if isinstance(err, str):
        return "", err
    return "", ""


def _mentions_thinking_param(resp: httpx.Response) -> bool:
    """错误体是否指向思考控制参数（如 OpenAI 400 Unrecognized request argument）。"""
    try:
        text = resp.text.lower()
    except Exception:
        return False
    if "chat_template_kwargs" in text or "reasoning_effort" in text:
        return True
    return "unrecognized" in text and "argument" in text


# ── 预置 JSON Schema 定义，供 DeductionLLMClient.chat_json() 使用 ──
_JSON_SCHEMAS: dict[str, dict] = {
    "l1_entities": {
        "type": "object",
        "properties": {
            "entities": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "name": {"type": "string"},
                        "aliases": {"type": "array", "items": {"type": "string"}},
                        "type": {"type": "string"},
                        "description": {"type": "string"},
                    },
                    "required": ["name", "type"]
                }
            }
        },
        "required": ["entities"]
    },
    "l2_results": {
        "type": "object",
        "properties": {
            "results": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "name": {"type": "string"},
                        "tier": {"type": "integer", "minimum": 1, "maximum": 3},
                        "reason": {"type": "string"},
                        "group": {"type": "string"},
                    },
                    "required": ["name", "tier"]
                }
            }
        },
        "required": ["results"]
    },
    "l3_decisions": {
        "type": "object",
        "properties": {
            "downgrades": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "name": {"type": "string"},
                        "reason": {"type": "string"},
                    },
                    "required": ["name"]
                }
            },
            "merges": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "keep": {"type": "string"},
                        "discard": {"type": "array", "items": {"type": "string"}},
                        "reason": {"type": "string"},
                    },
                    "required": ["keep"]
                }
            },
            "notes": {"type": "string"},
        },
        "required": ["downgrades", "merges"]
    },
    # ── 扩展 Schema ──
    "persona": {
        "type": "object",
        "properties": {
            "persona": {"type": "string"},
            "background": {"type": "string"},
            "goals": {"type": "array", "items": {"type": "string"}},
        },
        "required": ["persona", "background", "goals"]
    },
    "graph_extract": {
        "type": "object",
        "properties": {
            "entities": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "entity": {"type": "string"},
                        "type": {"type": "string"},
                        "description": {"type": "string"},
                    },
                    "required": ["entity", "type"]
                }
            },
            "relations": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "source": {"type": "string"},
                        "target": {"type": "string"},
                        "relation": {"type": "string"},
                        "evidence": {"type": "string"},
                    },
                    "required": ["source", "target", "relation"]
                }
            },
        },
        "required": ["entities", "relations"]
    },
    "intel_sort": {
        "type": "object",
        "properties": {
            "entities": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "name": {"type": "string"},
                        "type": {"type": "string"},
                        "aliases": {"type": "array", "items": {"type": "string"}},
                        "parent": {"type": "string"},
                        "sub_entities": {"type": "array", "items": {"type": "string"}},
                        "role": {"type": "string"},
                    },
                    "required": ["name"]
                }
            }
        },
        "required": ["entities"]
    },
    "ontology_gen": {
        "type": "object",
        "properties": {
            "entities": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "name": {"type": "string"},
                        "description": {"type": "string"},
                        "properties": {"type": "array", "items": {"type": "string"}},
                    },
                    "required": ["name"]
                }
            },
            "relations": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "name": {"type": "string"},
                        "description": {"type": "string"},
                        "from_type": {"type": "string"},
                        "to_type": {"type": "string"},
                    },
                    "required": ["name"]
                }
            },
        },
        "required": ["entities", "relations"]
    },
    "narrative_sort": {
        "type": "object",
        "properties": {
            "entities": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "name": {"type": "string"},
                        "aliases": {"type": "array", "items": {"type": "string"}},
                        "reason": {"type": "string"},
                    },
                    "required": ["name"]
                }
            }
        },
        "required": ["entities"]
    },
    "optimizer_eval": {
        "type": "object",
        "properties": {
            "success": {"type": "boolean"},
            "win_score": {"type": "number"},
            "cost": {"type": "number"},
            "rationale": {"type": "string"},
        },
        "required": ["success", "win_score", "cost"]
    },
    "convergence": {
        "type": "object",
        "properties": {
            "resolved": {"type": "boolean"},
            "verdict": {"type": "string"},
        },
        "required": ["resolved"]
    },
    "best_effort_verdict": {
        "type": "object",
        "properties": {
            "verdict": {"type": "string"},
            "confidence": {"type": "string"},
            "missing": {"type": "string"},
        },
        "required": ["verdict"]
    },
    "domain_detect": {
        "type": "object",
        "properties": {
            "domain": {"type": "string"},
            "confidence": {"type": "number"},
        },
        "required": ["domain", "confidence"]
    },
    "seed_extract": {
        "type": "object",
        "properties": {
            "entities": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "name": {"type": "string"},
                        "metrics": {"type": "object"},
                    },
                    "required": ["name", "metrics"]
                }
            }
        },
        "required": ["entities"]
    },
    "strategy_single": {
        "type": "object",
        "properties": {
            "action_type": {"type": "string"},
            "target": {"type": "string"},
            "intensity": {"type": "number"},
            "rationale": {"type": "string"},
            "visibility": {"type": "string", "enum": ["public", "private"]},
        },
        "required": ["action_type"]
    },
    "strategy_multi": {
        "type": "object",
        "properties": {
            "budget": {"type": "number"},
            "actions": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "action_type": {"type": "string"},
                        "weight": {"type": "number"},
                        "target": {"type": "string"},
                        "visibility": {"type": "string", "enum": ["public", "private"]},
                    },
                    "required": ["action_type", "weight"]
                }
            },
            "rationale": {"type": "string"},
        },
        "required": ["actions"]
    },
    # 注意：根必须为 object——Strata/OpenAI 等引擎要求 response_format schema 的
    # 根为对象（type: array 根直接 400："response_format schema must accept only
    # JSON objects at its root"）。候选列表包进 actions 字段；决策提示词
    # （_CANDIDATE_PROMPT）与 _parse_candidates 已同步该格式（兼容旧版裸数组）。
    "strategy_candidates": {
        "type": "object",
        "properties": {
            "actions": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "action": {"type": "string"},
                        "target": {"type": "string"},
                        "content": {"type": "string"},
                        "rationale": {"type": "string"},
                        "risk_level": {"type": "string"},
                    },
                    "required": ["action"]
                },
            },
        },
        "required": ["actions"],
    },
    "report_quantified": {
        "type": "object",
        "properties": {
            "narrative": {"type": "string"},
            "recommendations": {"type": "array", "items": {"type": "string"}},
            "risk_alerts": {"type": "array", "items": {"type": "string"}},
            "character_arcs": {"type": "array", "items": {"type": "string"}},
            "conclusion": {"type": "string"},
        },
        "required": ["narrative"]
    },
    "env_impact": {
        "type": "object",
        "properties": {
            "舆论风向": {"type": "number"},
            "抗议规模": {"type": "number"},
            "媒体关注": {"type": "number"},
            "国际压力": {"type": "number"},
            "社会分裂": {"type": "number"},
        },
    },
    "action_fallback": {
        "type": "object",
        "properties": {
            "action": {"type": "string"},
            "target": {"type": "string"},
            "content": {"type": "string"},
            "visibility": {"type": "string", "enum": ["public", "private"]},
        },
        "required": ["action"]
    },
}


class DeductionLLMClient:
    """Lightweight LLM client for StrategyForge deduction engine."""

    def __init__(
        self,
        api_base: str | None = None,
        api_key: str | None = None,
        model: str | None = None,
    ):
        from strategy_forge.core.providers import registry

        resolved = registry.resolve_for_llm_client()
        self.api_base = (api_base or resolved.get("api_base", "")).rstrip("/")
        self.api_key = api_key or resolved.get("api_key", "")
        self.model = model or resolved.get("model", "")
        self._http: httpx.AsyncClient | None = None
        # 引擎是否曾拒绝思考控制参数（400 Unrecognized argument）——学习记录
        # 存模块级 _rejected_thinking_params（按 (api_base, model) 键控），
        # 跨临时实例持久，见该字典注释
        # 超时种子值在构造时确定（不依赖 _ensure_client），便于测试与环境注入
        # 优先级: FORGE_LLM_*_TIMEOUT env > UI保存值 > config默认值
        _env_conn = os.getenv("FORGE_LLM_CONNECT_TIMEOUT")
        self._conn_timeout = float(_env_conn) if _env_conn else max(10.0, _reg.connect_timeout)
        _env_gen = os.getenv("FORGE_LLM_GENERATION_TIMEOUT")
        self._gen_timeout = float(_env_gen) if _env_gen else _reg.generation_timeout

    @property
    def _thinking_rejected(self) -> bool:
        """本客户端配置的引擎是否曾以 400 拒绝思考控制参数（跨实例记忆）。"""
        return _rejected_thinking_params.get((self.api_base, self.model), False)

    async def _ensure_client(self):
        if self._http is not None:
            return
        # P2 修复：优先复用模块级共享池（见 _shared_http_pool 注释）——
        # 同配置的临时客户端不再各自新建连接池。显式注入 _http 的调用方
        # （测试 MockTransport 等）不受影响。
        key = (self.api_base, self.api_key, self.model,
               self._conn_timeout, self._gen_timeout)
        pool = _shared_http_pool.get(key)
        if pool is None:
            headers = {"Content-Type": "application/json"}
            if self.api_key:
                headers["Authorization"] = f"Bearer {self.api_key}"
            # 连接池上限：0 表示按并发自动派生，保证 >= FORGE_MAX_CONCURRENT 且留余量
            mc = max(1, _reg.max_concurrent)
            max_conn = config.deduction_http_max_connections or max(100, mc * 2)
            max_keep = config.deduction_http_max_keepalive or max(20, mc)
            # [A] 双层超时：连接(短)/生成(长) 在 __init__ 已算好；gen=0 表示无上限
            read_t = None if self._gen_timeout <= 0 else self._gen_timeout
            pool = httpx.AsyncClient(
                timeout=httpx.Timeout(connect=self._conn_timeout,
                                      read=read_t,
                                      write=read_t,
                                      pool=self._conn_timeout),
                headers=headers,
                limits=httpx.Limits(max_connections=max_conn,
                                    max_keepalive_connections=max_keep),
            )
            # 标记共享：close() 不关闭它（其他实例仍在引用，进程级存活）
            with contextlib.suppress(Exception):
                pool._forge_shared = True
            _shared_http_pool[key] = pool
        self._http = pool

    async def chat(
        self,
        messages: list[dict] | list[Message],
        system: str = "",
        tools=None,
        max_tokens: int = 0,
        temperature: float = 1.0,
        thinking: bool | None = None,
        **kwargs,
    ) -> DeductionLLMResponse:
        await self._ensure_client()

        full_messages: list[dict] = []
        if system:
            full_messages.append({"role": "system", "content": system})
        for m in messages:
            if isinstance(m, Message):
                full_messages.append({"role": m.role, "content": m.content})
            elif isinstance(m, dict):
                full_messages.append(m)
            else:
                full_messages.append({"role": "user", "content": str(m)})

        payload: dict = {
            "model": self.model,
            "messages": full_messages,
            "temperature": temperature,
        }
        if max_tokens:
            payload["max_tokens"] = max_tokens
        # 深度思考注入（两级）：
        # ① 调用方显式 thinking=False → 恒注入关思考——辅助微调用（反思/ToM/
        #    纠错/回溯等，输出 ≤300 字且有截断/元指令护栏）在推理模型上 CoT
        #    时延远超其质量收益（实测多数调用产出"无需调整"）；引擎拒绝该
        #    参数（400）时由 _request_with_retry 剥离重试并记住（_thinking_rejected）。
        # ② 全局开关关（UI 设置 → registry.deep_thinking）时对非结构化调用注入
        #    关思考参数，大规模推演显著提速（部分决策质量换算力）。
        # thinking=None/True 且开关开 → 不注入，保留模型默认思考（叙事等
        # 用户可见内容质量优先）。结构化（json_schema）调用不受影响——chat_json
        # 已对其恒注入关思考（防推理模型占满输出预算触发 structured_output_failed）。
        # 非推理模型下所有注入均为无害 no-op。
        if ((thinking is False or not _reg.deep_thinking)
                and not self._thinking_rejected
                and "chat_template_kwargs" not in kwargs):
            kwargs["chat_template_kwargs"] = {"enable_thinking": False}
        payload.update({k: v for k, v in kwargs.items() if v is not None})

        t0 = time.monotonic()
        try:
            # 并发信号量由 _request_with_retry 按单次请求粒度持有——退避睡眠与
            # 预算升级重试不再占槽（旧版整体持锁：mc=2 时一个重试睡眠即阻塞
            # 其他所有请求，故障期等待时间被成倍放大）
            resp = await self._request_with_retry(payload)
            data = resp.json()
            elapsed_ms = int((time.monotonic() - t0) * 1000)
            # 逐层存在性检查：网关 200+error 体 / content=null 时抛出带响应
            # 片段的明确异常或返回空串，不再裸下标 KeyError / 透传 None
            content = _extract_content(data)
            usage = data.get("usage", {})
            stats = TokenStats(
                prompt_tokens=usage.get("prompt_tokens", 0),
                completion_tokens=usage.get("completion_tokens", 0),
                total_tokens=usage.get("total_tokens", 0),
                model=self.model,
                duration_ms=elapsed_ms,
            )
            # Auto-accumulate if context is set
            from .token_counter import _current_phase, _current_round, _current_session, accumulator
            sid = _current_session.get()
            if sid:
                accumulator.record(sid, _current_phase.get(), _current_round.get(), stats)
            else:
                logger.warning("[Token] session context not set, skipping accumulation (phase=%s tokens=%d)",
                             _current_phase.get(), stats.total_tokens)
            return DeductionLLMResponse(content, token_stats=stats)
        except LLMConnectionError:
            raise  # 连接故障直接传播，不套 except Exception 吞掉
        except Exception as e:
            logger.error("[LLM] Chat request failed: %s", e)
            raise

    # 可重试的状态码：429 限流 + 5xx 服务端错误
    _RETRYABLE_STATUS = frozenset({429, 500, 502, 503, 504})

    # 结构化输出失败（引擎明确报告 finish_reason=length 截断，如 Strata 的
    # structured_output_failed）：同参盲目重试必败——推理模型每次重新生成思考
    # 直至耗尽 max_tokens 预算，单次失败即浪费一整轮推理算力（实测 ~8s、0 输出）。
    # 正确响应是倍增输出预算后重试（引擎错误消息自身即如此建议）；升级耗尽后
    # 抛带上下文的 LLMResponseError，不再退避。
    _MAX_BUDGET_ESCALATIONS = 2
    _BUDGET_ESCALATION_CAP = 16384
    # chat_json 注入的思考控制参数（vLLM/SGLang/LM Studio/Strata 约定）；
    # 引擎不识别而 400 时剥离重试并记住，后续不再注入
    _THINKING_PARAM_KEYS = ("chat_template_kwargs", "reasoning_effort")

    async def _request_with_retry(self, payload: dict) -> httpx.Response:
        """发送 chat 请求，对 429/5xx 与传输类错误做指数退避重试（面向云端高并发）。

        非可重试的 4xx（400/401/403/404 等）立即抛出；重试用 asyncio.sleep（不阻塞
        事件循环），并发信号量仅在 HTTP 请求期间持有——退避睡眠不占槽位。
        429 若带 Retry-After 头则优先遵循该延迟。
        structured_output_failed 单独处理：倍增预算重试、不退避（见 _MAX_BUDGET_ESCALATIONS）。
        """
        url = f"{self.api_base}/chat/completions"
        max_retries = max(0, int(config.deduction_llm_max_retries))
        base = max(0.0, float(config.deduction_llm_retry_base))
        cap = max(base, float(config.deduction_llm_retry_cap))
        attempt = 0
        escalations = 0
        while True:
            try:
                # 按请求持锁：仅 HTTP 请求本身占用并发槽位
                async with _ensure_global_sem():
                    resp = await self._http.post(url, json=payload)
            except (httpx.TransportError, httpx.TimeoutException) as e:
                is_conn = isinstance(e, (httpx.ConnectError, httpx.ConnectTimeout))
                is_gen = isinstance(e, (httpx.ReadTimeout, httpx.WriteTimeout))
                if attempt >= max_retries:
                    if is_conn:
                        raise LLMConnectionError(
                            f"LLM 无法连接：{url}（{type(e).__name__}: {e}，"
                            f"已重试 {max_retries} 次仍无法建立连接。请检查服务端是否正在运行、URL 是否正确）",
                            endpoint=url, retries=max_retries, cause=str(e)) from e
                    if is_gen:
                        raise LLMConnectionError(
                            f"LLM 响应超时：{url}（{type(e).__name__}: {e}，"
                            f"已等待 {self._gen_timeout:.0f}s 无数据，已重试 {max_retries} 次。"
                            f"如需设上限可配 FORGE_LLM_GENERATION_TIMEOUT）",
                            endpoint=url, retries=max_retries, cause=str(e)) from e
                    raise LLMConnectionError(
                        f"LLM 请求失败：{url}（{type(e).__name__}: {e}，"
                        f"已重试 {max_retries} 次仍失败）",
                        endpoint=url, retries=max_retries, cause=str(e)) from e
                delay = self._retry_delay(attempt, base, cap, None)
                att_name = type(e).__name__
                logger.warning("[LLM] %s(%s)，第 %d/%d 次重试，%.1fs 后…",
                               "网络错误" if is_conn else ("超时" if is_gen else "传输错误"),
                               att_name, attempt + 1, max_retries, delay)
                await asyncio.sleep(delay)
                attempt += 1
                continue

            # 引擎不识别思考控制参数（如 OpenAI 400 Unrecognized request argument）：
            # 剥离后重试一次；学习一次后 chat_json 不再注入
            if (resp.status_code == 400 and not self._thinking_rejected
                    and any(k in payload for k in self._THINKING_PARAM_KEYS)
                    and _mentions_thinking_param(resp)):
                _rejected_thinking_params[(self.api_base, self.model)] = True
                payload = {k: v for k, v in payload.items()
                           if k not in self._THINKING_PARAM_KEYS}
                logger.warning("[LLM] 引擎不识别思考控制参数（400），已剥离后重试：%s",
                               resp.text[:150])
                continue

            err_code, err_msg = _error_body(resp)
            structured_fail = (err_code == "structured_output_failed"
                               or "structured output" in err_msg.lower())
            if structured_fail and (resp.status_code == 400
                                    or resp.status_code in self._RETRYABLE_STATUS):
                # 截断 vs 格式错误判别：引擎消息带 json.loads 解析位置 "char N" 时，
                # N 远低于输出预算 → 模型产出的是「完整但非法」的 JSON（如照抄
                # 提示词示例的前导 +），倍增预算必以同样方式再败——2026-12 E2E
                # 实测：char 9 错误 100→200→400 三次全败。快速失败并交回引擎原因；
                # 仅当位置接近/超出预算（或无位置信息）才按截断处理倍增预算
                _pos = re.search(r"char (\d+)", err_msg)
                _mt = int(payload.get("max_tokens") or 0)
                if _pos and _mt > 0 and int(_pos.group(1)) < _mt:
                    raise LLMResponseError(
                        f"LLM 引擎结构化输出失败：{err_msg[:200]}"
                        f"（解析错误位置 char {_pos.group(1)} 远低于输出预算 {_mt}"
                        f"——模型输出格式非法而非预算截断，同参重试无意义）")
                if escalations < self._MAX_BUDGET_ESCALATIONS:
                    escalations += 1
                    mt = int(payload.get("max_tokens") or 0)
                    # P1 修复：预算升级只升不降——旧版 min(CAP, mt*2) 在
                    # mt≥CAP 时恒等于 CAP（同预算原地重试必以同样方式再败，
                    # 升级名额白白烧掉）；未设预算按 8192 起算。
                    # 保留实测 12000→16384 行为（12000<CAP → min(CAP,24000)）。
                    if not mt:
                        new_mt = 8192
                    elif mt < self._BUDGET_ESCALATION_CAP:
                        new_mt = min(self._BUDGET_ESCALATION_CAP, mt * 2)
                    else:
                        new_mt = mt * 2
                    payload = {**payload, "max_tokens": new_mt}
                    logger.warning("[LLM] structured_output_failed（%s），输出预算 %s→%d 倍增重试（%d/%d）",
                                   err_msg[:100], mt or "引擎默认", new_mt,
                                   escalations, self._MAX_BUDGET_ESCALATIONS)
                    continue
                raise LLMResponseError(
                    f"LLM 引擎结构化输出失败：{err_msg[:200]}"
                    f"（输出预算已升级至 {payload.get('max_tokens')} token 仍不完整——"
                    f"模型思考过长或输出预算不足，请检查模型的最大输出/上下文窗口配置）")

            if resp.status_code in self._RETRYABLE_STATUS and attempt < max_retries:
                delay = self._retry_delay(attempt, base, cap, resp)
                logger.warning("[LLM] %s，第 %d/%d 次重试，%.1fs 后…",
                               resp.status_code, attempt + 1, max_retries, delay)
                await asyncio.sleep(delay)
                attempt += 1
                continue
            # 不可重试的 4xx：带上响应体原因再抛。引擎拒绝理由（如 schema 根
            # 非对象、参数不识别）都在 error body 里，旧版 raise_for_status 只留
            # "Client error '400 Bad Request'"——Strata 400 事故中排查只能重发
            # 原始 HTTP 才能看到根因
            if 400 <= resp.status_code < 500:
                raise LLMResponseError(
                    f"LLM 引擎拒绝请求（HTTP {resp.status_code}）: "
                    f"{(err_msg or resp.text)[:300]}")
            resp.raise_for_status()
            return resp

    @staticmethod
    def _retry_delay(attempt: int, base: float, cap: float,
                     resp: httpx.Response | None) -> float:
        # 429 优先遵循 Retry-After（秒）
        if resp is not None and resp.status_code == 429:
            ra = resp.headers.get("Retry-After")
            if ra:
                try:
                    return min(float(ra), cap)
                except (TypeError, ValueError):
                    pass
        # 指数退避 + 抖动，封顶 cap
        return min(base * (2 ** attempt) + random.uniform(0, base), cap)

    async def chat_json(
        self,
        messages: list[dict] | list[Message],
        system: str = "",
        schema_name: str = "l1_entities",
        max_tokens: int = 0,
        temperature: float = 0,
        **kwargs,
    ) -> DeductionLLMResponse:
        """使用 JSON Schema 约束的 chat 调用，根治 JSON 格式错误。

        schema_name 可选:
          l1_entities:  Layer1 归一化实体输出
          l2_results:   Layer2 分级判定结果
          l3_decisions: Layer3 交叉裁决输出
        """
        schema = _JSON_SCHEMAS.get(schema_name)
        if schema:
            kwargs["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": schema_name, "schema": schema},
            }
            # 推理模型保护：思考（reasoning）占满 max_tokens 输出预算 → 结构化
            # JSON 被截断 → 引擎报 structured_output_failed（实测 502，且同参
            # 盲目重试每次浪费一整轮思考算力）。抽取/分类任务无需深思，默认注入
            # 关思考开关（config.deduction_llm_structured_thinking 可恢复思考）；
            # 引擎不识别该参数而 400 时由 _request_with_retry 剥离重试并记住。
            if (not self._thinking_rejected
                    and not config.deduction_llm_structured_thinking):
                kwargs.setdefault("chat_template_kwargs", {"enable_thinking": False})
        return await self.chat(messages, system=system,
                               max_tokens=max_tokens, temperature=temperature, **kwargs)

    async def close(self):
        # P2 修复：共享池客户端不关闭（进程级存活，其他实例仍在引用）；
        # 仅关闭本实例显式注入/独占创建的连接
        if self._http is not None and not getattr(self._http, "_forge_shared", False):
            await self._http.aclose()
        self._http = None

