"""StrategyForge config API — delegates to providers.registry."""
from __future__ import annotations

from fastapi import APIRouter
from pydantic import BaseModel

from strategy_forge.core.providers import _mask_key, registry

router = APIRouter(prefix="/api/forge/config", tags=["config"])


def _is_masked(k: str | None, stored_key: str = "") -> bool:
    """判断请求携带的是否为脱敏串（GET /config/* 返回的掩码被前端原样回传）。

    修复（第二轮审计 P2-12）：旧版仅凭子串嗅探（含 * 或 • 即视为脱敏串）——
    真实 Key 若含 * / •（部分服务商 base64 变体 Key）会被静默弃存，用户
    永远无法存入该 Key。现与存储值的掩码输出精确比对；• 为历史版本掩码
    形态，保留子串嗅探（历史库中不可能存在含 • 的真实 Key 约定）。"""
    k = (k or "").strip()
    if not k:
        return False
    if "•" in k:
        return True
    if "*" in k:
        return k == _mask_key(stored_key or "")
    return False


class LLMConfigUpdate(BaseModel):
    llm_base_url: str = ""
    llm_api_key: str = ""
    llm_model: str = ""
    provider_slug: str = ""
    llm_temperature: float = 0.6


class EmbedConfigUpdate(BaseModel):
    embedding_api_base: str = ""
    embedding_api_key: str = ""
    embedding_model_name: str = ""
    provider_slug: str = ""


class ModelListRequest(BaseModel):
    base_url: str = ""
    api_key: str = ""


# ── Provider catalog ──
@router.get("/providers")
async def list_providers():
    return {"providers": registry.get_providers()}


# ── LLM config ──
@router.get("/llm")
async def get_llm_config():
    return {
        "provider_slug": registry.llm_provider_slug,
        "llm_base_url": registry.llm_base_url,
        "llm_model": registry.llm_model,
        "llm_api_key": _mask_key(registry.llm_api_key),
        "llm_temperature": registry.llm_temperature,
    }

@router.post("/llm")
async def update_llm(body: LLMConfigUpdate):
    # 用 model_fields_set 区分"请求未携带该字段"与"显式传空串"：
    # 未携带 → 保留当前值；显式传值 → 更新（旧写法 `x or x == ""` 恒真，
    # 部分字段更新会把未传字段静默清空）。
    fields = body.model_fields_set
    if "llm_base_url" in fields:
        registry.llm_base_url = (body.llm_base_url or "").rstrip("/")
    if "llm_api_key" in fields and not _is_masked(body.llm_api_key, registry.llm_api_key):
        registry.llm_api_key = body.llm_api_key
    if "llm_model" in fields:
        registry.llm_model = body.llm_model
    if "provider_slug" in fields:
        registry.llm_provider_slug = body.provider_slug
    if "llm_temperature" in fields:
        registry.llm_temperature = body.llm_temperature
    registry.save()
    return {"status": "ok"}


# ── Embedding config ──
@router.get("/embedding")
async def get_embed_config():
    return {
        "provider_slug": registry.embed_provider_slug,
        "embedding_api_base": registry.embedding_api_base,
        "embedding_model_name": registry.embedding_model_name,
        "embedding_api_key": _mask_key(registry.embedding_api_key),
    }

@router.post("/embedding")
async def update_embed(body: EmbedConfigUpdate):
    fields = body.model_fields_set
    if "embedding_api_base" in fields:
        registry.embedding_api_base = (body.embedding_api_base or "").rstrip("/")
    if "embedding_api_key" in fields and not _is_masked(body.embedding_api_key, registry.embedding_api_key):
        registry.embedding_api_key = body.embedding_api_key
    if "embedding_model_name" in fields:
        registry.embedding_model_name = body.embedding_model_name
    if "provider_slug" in fields:
        registry.embed_provider_slug = body.provider_slug
    registry.save()
    return {"status": "ok"}


# ── Model listing + test ──
def _real_key_or(req_key: str, stored_key: str = "") -> str:
    """脱敏串、空、或 'local' 时直接返回空字符串。
    本地服务无需 key，云端服务需用户显式输入。不再回退到存储值。

    修复（第二轮审计 P2-12）：旧版对含 * 的串一律弃用——真实 Key 含 *
    （base64 变体）时测试连接恒用空 key 失败。现仅当请求串与存储值的
    掩码精确一致时才判定为"脱敏串回传"；• 为历史掩码形态保留嗅探。"""
    k = (req_key or "").strip()
    if not k or k.lower() == "local":
        return ""
    if "•" in k:
        return ""
    if "*" in k and k == _mask_key(stored_key or ""):
        return ""
    return k


# ── Engine config (non-endpoint: rounds, agents, concurrency, retrieval, timeouts) ──

class EngineConfigUpdate(BaseModel):
    default_rounds: int = 10
    max_agents: int = 10000
    candidate_count: int = 3
    llm_temperature: float = 0.6
    max_concurrent: int = 2
    retrieve_top_k: int = 5
    similarity_threshold: float = 0.4
    recall_rel_boost: bool = True
    event_hybrid: bool = True
    deep_thinking: bool = True
    chunk_size: int = 6000
    llm_timeout: int = 300
    connect_timeout: int = 60
    generation_timeout: int = 1800
    retry_passes: int = 3
    sim_fail_threshold: float = 0.75


@router.get("/engine")
async def get_engine_config():
    from strategy_forge.core.config import config as _cfg
    d = registry._data
    return {
        "default_rounds": int(d.get("default_rounds", _cfg.deduction_default_rounds)),
        "max_agents": int(d.get("max_agents", _cfg.deduction_max_agents)),
        "candidate_count": int(d.get("candidate_count", _cfg.deduction_candidate_count)),
        "llm_temperature": float(d.get("llm_temperature", _cfg.deduction_llm_temperature)),
        "max_concurrent": int(d.get("max_concurrent", _cfg.deduction_max_concurrent)),
        "retrieve_top_k": int(d.get("retrieve_top_k", _cfg.deduction_retrieve_top_k)),
        "similarity_threshold": float(d.get("similarity_threshold", _cfg.deduction_similarity_threshold)),
        "recall_rel_boost": bool(int(d.get("recall_rel_boost", "1")) if d.get("recall_rel_boost") is not None else True),
        "event_hybrid": bool(int(d.get("event_hybrid", "1")) if d.get("event_hybrid") is not None else True),
        "deep_thinking": registry.deep_thinking,
        "chunk_size": registry.chunk_size,
        "llm_timeout": int(d.get("llm_timeout", _cfg.deduction_llm_timeout)),
        "connect_timeout": int(d.get("connect_timeout", _cfg.deduction_llm_connect_timeout)),
        "generation_timeout": int(d.get("generation_timeout", _cfg.deduction_llm_generation_timeout)),
        "retry_passes": int(d.get("retry_passes", _cfg.deduction_llm_retry_passes)),
        "sim_fail_threshold": float(d.get("sim_fail_threshold", _cfg.deduction_sim_fail_ratio)),
    }


@router.post("/engine")
async def update_engine(body: EngineConfigUpdate):
    d = registry._data
    # exclude_unset：只写入请求显式携带的字段。前端不传 timeout 三件套等字段时，
    # 保留已存储/env 值，不再被 pydantic 默认值静默覆写。
    updates = body.model_dump(exclude_unset=True)
    # 输入钳制（防误操作/恶意请求导致资源放大或静默改变推演行为）。
    # 修复（第二轮审计 P2-11）：旧版只钳 4 个字段，candidate_count/
    # retrieve_top_k/两个阈值/retry_passes/三个 timeout 直通入库——
    # sim_fail_threshold=0 任何 agent 故障即中断全部推演、负 timeout
    # 令 httpx 报错、similarity_threshold>1 检索恒空。
    _clamps = {
        "max_concurrent": (1, 64),
        "max_agents": (1, 10000),
        "chunk_size": (256, 65536),
        "default_rounds": (1, 200),
        "candidate_count": (1, 50),
        "retrieve_top_k": (1, 100),
        "similarity_threshold": (0.0, 1.0),
        "sim_fail_threshold": (0.0, 1.0),
        "retry_passes": (0, 10),
        "llm_timeout": (5, 7200),
        "connect_timeout": (5, 600),
        "generation_timeout": (30, 86400),
        "llm_temperature": (0.0, 2.0),
    }
    for field, (lo, hi) in _clamps.items():
        if field in updates:
            val = updates[field]
            if isinstance(val, bool) or not isinstance(val, (int, float)):
                continue
            updates[field] = max(lo, min(hi, val))
    d.update(updates)
    registry.save()
    return {"status": "ok"}


@router.post("/list-models")
async def list_models(body: ModelListRequest):
    return await registry.list_models(body.base_url, _real_key_or(body.api_key, registry.llm_api_key))


@router.post("/test-connection")
async def test_connection(body: ModelListRequest):
    return await registry.test_connection(body.base_url, _real_key_or(body.api_key, registry.llm_api_key))


# ── Reload ──
@router.post("/reload")
async def reload():
    registry.reload()
    return {"status": "ok"}
