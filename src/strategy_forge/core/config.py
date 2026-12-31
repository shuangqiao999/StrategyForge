"""Minimal configuration for StrategyForge — non-endpoint settings only.

All LLM/embedding endpoint resolution is delegated to core.providers.registry.
Hardcoded addresses and model names are FORBIDDEN here.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path


def _get_root() -> Path:
    if getattr(sys, "frozen", False):
        return Path(sys.executable).parent
    return Path.cwd()


def _get_data_dir() -> Path:
    env_data = os.getenv("FORGE_DATA_DIR", "")
    if env_data:
        p = Path(env_data)
        if p.is_absolute():
            return p
        _log_env_once("FORGE_DATA_DIR", env_data, "not-absolute")
    else:
        _log_env_once("FORGE_DATA_DIR", "", "unset")
    return _get_root() / "data"

_data_logged: set = set()

def _log_env_once(key: str, val: str, reason: str):
    if key in _data_logged:
        return
    _data_logged.add(key)
    import logging
    logging.getLogger("strategy_forge").info("ENV %s=%s (%s → fallback to %s)",
        key, val[:80] if val else "(empty)", reason, str(_get_root() / "data" if reason != "unset" else "root/data"))


class DeductionConfig:
    """Non-endpoint configuration (rounds, agents, concurrency, data paths)."""

    def __init__(self):
        self.project_root = _get_root()
        self.deduction_data_dir = _get_data_dir()
        self.deduction_max_agents = int(os.getenv("FORGE_MAX_AGENTS", "10000"))
        self.deduction_default_rounds = int(os.getenv("FORGE_DEFAULT_ROUNDS", "10"))
        self.deduction_candidate_count = int(os.getenv("FORGE_CANDIDATE_COUNT", "3"))
        # 模拟决策 LLM 温度（可调；接入 SimulationEngine，设置界面/env 真实生效）。
        # 结构化阶段(本体/图谱/情报/种子)仍用各自的低温 0.1，不受此值影响。
        self.deduction_llm_temperature = float(os.getenv("FORGE_LLM_TEMPERATURE", "0.6"))
        # LLM 全局并发上限（所有 chat/chat_json 调用经同一信号量）。默认 4：
        # 本地推理服务（vLLM/Strata 连续批处理，或 LM Studio 服务端排队）下
        # 4 路并发吞吐显著优于 2 而延迟增幅有限；弱机亦安全——服务端自行排队，
        # 客户端 httpx 连接池按本值自动派生（≥100）。云端高并发场景按需上调。
        self.deduction_max_concurrent = int(os.getenv("FORGE_MAX_CONCURRENT", "4"))
        self.deduction_retrieve_top_k = int(os.getenv("FORGE_RETRIEVE_TOP_K", "5"))
        self.deduction_similarity_threshold = float(os.getenv("FORGE_SIMILARITY_THRESHOLD", "0.4"))
        # 动态事件表混合检索(向量+BM25)开关，默认开启；开启时靠 RRF 排序而非余弦阈值。
        self.deduction_event_hybrid = os.getenv("FORGE_EVENT_HYBRID", "1") == "1"
        # 云端 API 并发容错：429/5xx/传输错误的指数退避重试（面向 vLLM/云端高并发）
        self.deduction_llm_max_retries = int(os.getenv("FORGE_LLM_MAX_RETRIES", "3"))
        self.deduction_llm_retry_base = float(os.getenv("FORGE_LLM_RETRY_BASE", "1.0"))
        self.deduction_llm_retry_cap = float(os.getenv("FORGE_LLM_RETRY_CAP", "30.0"))
        # 结构化输出（json_schema）调用是否允许"思考"。默认关闭：推理模型的思考
        # （reasoning）占满 max_tokens 输出预算 → 结构化 JSON 被截断 → 引擎报
        # structured_output_failed（502，且同参盲目重试浪费数倍算力）。关闭时
        # chat_json 注入 chat_template_kwargs.enable_thinking=false；引擎不识别
        # 该参数而 400 时客户端自动剥离重试，不影响可用性。置 1 恢复思考。
        self.deduction_llm_structured_thinking = os.getenv("FORGE_LLM_STRUCTURED_THINKING", "0") == "1"
        # 深度思考总开关（UI 设置暴露）：非结构化调用（agent 决策/叙事生成）是否允许
        # 推理模型思考。默认开=现状（质量优先）；关闭时注入
        # chat_template_kwargs.enable_thinking=false，大规模推演显著提速但决策
        # 质量可能下降。结构化（json_schema）调用不受此开关影响（恒快速模式，
        # 见 deduction_llm_structured_thinking——思考占满输出预算会触发 502）。
        self.deduction_llm_deep_thinking = os.getenv("FORGE_LLM_DEEP_THINKING", "1") == "1"
        # httpx 连接池上限（0=按并发自动派生，保证 >= FORGE_MAX_CONCURRENT）
        self.deduction_http_max_connections = int(os.getenv("FORGE_HTTP_MAX_CONNECTIONS", "0"))
        self.deduction_http_max_keepalive = int(os.getenv("FORGE_HTTP_MAX_KEEPALIVE", "0"))
        # LLM 请求超时（秒，最小 10，默认 300）。
        # 如需精细控制可用下层变量覆盖；本值为向后兼容兜底（未设 connect/gen 时统一生效）。
        self.deduction_llm_timeout = float(os.getenv("FORGE_LLM_TIMEOUT", "300.0"))
        # 连接/握手超时（短，快速判定不可达）；生成超时（长，允许大上下文 prefill / 122B 慢速生成）。
        # 生成超时默认 1800s（有限值）：旧默认 0 会映射为 httpx read=None（无限等待），
        # 服务端挂起时请求将永久占用全局并发信号量槽位，导致全场静默停摆。
        # 仅当显式设置 FORGE_LLM_GENERATION_TIMEOUT=0 时才允许无限等待。
        self.deduction_llm_connect_timeout = float(os.getenv("FORGE_LLM_CONNECT_TIMEOUT", "60.0"))
        self.deduction_llm_generation_timeout = float(os.getenv("FORGE_LLM_GENERATION_TIMEOUT", "1800"))
        # 连接故障时在模拟阶段额外重试的次数（每次重试前等长退避）, 0=不额外重试
        self.deduction_llm_retry_passes = int(os.getenv("FORGE_LLM_RETRY_PASSES", "3"))
        # 触发模拟中断的故障 agent 比例（0–1），默认 0.75 即 3/4 agent 故障时中断
        self.deduction_sim_fail_ratio = min(1.0, max(0.0,
            float(os.getenv("FORGE_SIM_FAIL_THRESHOLD", "0.75"))))
        # 模拟阶段 token 优化（Plan B）：控制每 agent 决策 prompt 的上下文规模。
        # others_ctx 只渲染 Top-K 最相关他方(其余合并为全局摘要)，砍掉 O(N^2) 与逐轮膨胀。
        self.deduction_sim_others_topk = int(os.getenv("FORGE_SIM_OTHERS_TOPK", "10"))
        # 模拟召回(原著/事件)片段上限 + 单块字符预算。
        self.deduction_sim_recall_topk = int(os.getenv("FORGE_SIM_RECALL_TOPK", "4"))
        self.deduction_sim_recall_chars = int(os.getenv("FORGE_SIM_RECALL_CHARS", "2400"))
        # 注入决策 prompt 的近期事件条数。
        self.deduction_sim_recent_events = int(os.getenv("FORGE_SIM_RECENT_EVENTS", "4"))
        # 种子/情报 LLM 调用的输出上限（防多实体长 JSON 被服务端默认上限截断；
        # 需 prompt+max_tokens <= 模型 n_ctx，故值较大时确保上下文窗口足够）。
        self.deduction_seed_max_tokens = int(os.getenv("FORGE_SEED_MAX_TOKENS", "20000"))
        self.deduction_intel_max_tokens = int(os.getenv("FORGE_INTEL_MAX_TOKENS", "28000"))
        # 图抽取单块输出上限（大语义块内实体/关系更多，防被服务端默认上限截断丢尾）。
        self.deduction_graph_max_tokens = int(os.getenv("FORGE_GRAPH_MAX_TOKENS", "12000"))
        # 报告 LLM 输出上限（防长报告被服务端默认上限截断丢整份）。
        self.deduction_report_max_tokens = int(os.getenv("FORGE_REPORT_MAX_TOKENS", "30000"))
        # 动态事件召回：用 Kuzu 关系邻居(盟友/对手)增强 query，聚焦"与我有关系者"的事件。
        # 默认开（A/B 实测关系相关召回 +160%、0 回退）；FORGE_RECALL_REL_BOOST=0 可回退。
        self.deduction_recall_rel_boost = os.getenv("FORGE_RECALL_REL_BOOST", "1") == "1"
        self.deduction_recall_rel_max = int(os.getenv("FORGE_RECALL_REL_MAX", "4"))
        # LLM 审核开关：代码规则定基线后，LLM 审核边缘实体（默认启用）
        self.deduction_llm_review = os.getenv("FORGE_LLM_REVIEW", "1") == "1"
        self.deduction_chunk_size = int(os.getenv("FORGE_CHUNK_SIZE", "6000"))

    def __getattr__(self, name: str):
        raise AttributeError(
            f"DeductionConfig has no attribute '{name}'. "
            f"Check for typos in the field name or use an environment variable instead."
        )


config = DeductionConfig()
