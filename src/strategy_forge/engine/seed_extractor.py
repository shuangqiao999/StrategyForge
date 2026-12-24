"""Seed Data Extractor — LLM reads source material, extracts per-entity initial metrics.

Design: zero-config, single-LLM-call, graceful fallback to rule pack defaults.
Non-quantified (narrative) mode never calls this module.
"""
from __future__ import annotations

import logging
import re
from typing import Any

from ._utils import extract_text as _extract_text
from ._utils import parse_json as _parse_json

logger = logging.getLogger(__name__)

# 指标刻度锚点：帮助 LLM 将定性描述映射到 0-100 的具体数值
_METRIC_ANCHORS: dict[str, str] = {
    "strength": "军力/竞争力（100=压倒性优势, 50=势均力敌, 20=残破不堪）",
    "morale": "士气/满意度（80=昂扬, 50=正常, 20=低迷）",
    "supply": "补给（100=充足, 50=勉强维持, 20=告急, 5=断供）",
    "fatigue": "疲劳度（10=精力充沛, 50=明显疲态, 90=精疲力竭）",
    "leadership": "领导力（90=卓越, 50=合格, 20=指挥混乱）",
    "market_share": "市场份额（100=垄断, 30=前三, 5=边缘玩家）",
    "cash_flow": "现金流（100=充裕, 50=平衡, 20=紧张, 5=濒临断裂）",
    "brand": "品牌（90=顶级, 50=有知名度, 20=无辨识度）",
    "rnd": "研发（90=行业领先, 50=跟随, 20=落后）",
    "supply_chain": "供应链韧性（100=完全自主, 50=有备选, 20=单一节点风险, 5=高度脆弱）",
    "support_rate": "支持率（80=稳固, 50=浮动, 20=危险, 5=崩溃边缘）",
    "economy": "经济（100=繁荣, 50=平稳, 20=衰退）",
    "unity": "团结度（90=铁板一块, 50=有裂隙, 20=分裂边缘）",
    "intl_relations": "国际关系（80=广泛友好, 50=中性, 20=孤立）",
    "legislative_power": "立法权（100=绝对控制, 50=需谈判, 20=边缘化）",
    "population": "人口/用户量（100=超级大国/亿级用户, 50=中等, 20=少数）",
    "resources": "资源（100=富足, 50=自给, 20=匮乏）",
    "pollution": "污染（10=清洁, 50=中度, 90=严重危机）",
    "biodiversity": "生物多样性（90=完好, 50=退化中, 20=崩溃）",
    "stability": "稳定性（90=稳固, 50=有波动, 20=动荡）",
    "employment": "就业（90=充分, 50=正常, 20=高失业）",
    "infrastructure": "基础设施（90=先进, 50=够用, 20=陈旧）",
    "finance": "财政（100=盈余, 50=平衡, 20=赤字, 5=破产）",
    "satisfaction": "满意度（80=满意, 50=中性, 20=不满）",
    "tech_lead": "技术领先度（90=行业标杆, 50=紧跟, 20=落后一代）",
    "chip_stock": "芯片储备（100=充足, 50=勉强, 20=紧缺, 5=断供）",
    "talent_pool": "人才池（90=人才富集, 50=正常流动, 20=流失严重）",
    "patent_barrier": "专利壁垒（90=垄断级, 50=有护城河, 20=无保护）",
    "commercialization": "商业化能力（90=变现强劲, 50=有收入, 20=烧钱）",
    "narrative_dominance": "舆情主导力（80=引领舆论, 50=有存在感, 20=失语）",
    "public_trust": "公信力（80=高度信任, 50=中性, 20=质疑, 5=失信）",
    "polarization": "极化度（90=极度分裂, 50=有分化, 10=高度共识）",
    "media_reach": "媒体触达（90=全覆盖, 50=有传播, 20=边缘）",
}

_SEED_PROMPT = """你是一个数据提取器。从以下战略文本中识别所有具有战略决策能力的实体（国家、企业、组织、关键人物），为每个实体评估以下指标值（0-100 的整数）。

## 可用指标及参考刻度
{metrics_descriptions}

## 提取规则
- 只提取文本中明确提到的实体，不要凭空创建
- 如果文本给出了具体数值，直接使用；如果只有定性描述，依据上方的参考刻度映射到 0-100 的合理值
- 未提及的指标不要赋值（省略该字段）
- 不要添加上述列表中不存在的指标
$finance_rules
## 实体选择规则
- 提取具有独立战略决策权的实体（公司、主权国家、核心人物），不提取下属/部门/项目/产品
- 如果文本只提了行业泛指而未提具体公司 → 不提取
- 行业协会、联盟、论坛本身不提取，其成员公司才提取
{entity_filter}

## 提取示例
文本："A公司以26%份额领跑市场，B公司主力产品排名第二。原材料价格反弹至20万元/吨，多家企业成本承压。地区贸易联盟对新进入者加征反补贴税。"
正确提取：A公司(cash_flow=70, market_share=85)、B公司(cash_flow=55, market_share=60)
错误提取：← 不应提取"原材料"（大宗商品）"贸易联盟"（仅作为政策背景，无战略决策描述）"多家企业"（泛指）

## 输出 JSON（仅 JSON，无 markdown）
{{"entities": [
  {{"name": "实体名", "metrics": {{"strength": 85, "cash_flow": 60}}}}
]}}

## 文本
{source}"""


async def extract_seed_metrics(
    source: str,
    metrics: list[str],
    client: Any,
    max_chars: int = 20000,
    entity_names: list[str] | None = None,
) -> dict[str, dict[str, float]]:
    """Extract per-entity initial metrics from seed material via LLM.

    Args:
        source: Raw seed text (truncated to max_chars).
        metrics: List of metric names from the selected rule pack.
        client: DeductionLLMClient instance.
        max_chars: Max chars of source to send to LLM.
        entity_names: 白名单——仅提取这些实体（通常为 tier1 决策实体），避免悬空 seed。

    Returns:
        {entity_name: {metric: value}}, empty dict on any failure.
    """
    if not source or not metrics:
        return {}

    name_set = set(entity_names) if entity_names else None

    # 白名单归一化索引：LLM 输出的实体名常带括号/别名/空格变体，
    # 精确匹配会静默丢弃这些实体 → 精确/归一化/唯一包含三级匹配
    _strip_re = re.compile(r'[\s\u3000""\'\'\"\"\'\'()\[\]（）【】《》、,，.。·\-_—–]+')

    def _norm(s: str) -> str:
        return _strip_re.sub('', str(s or '').lower())

    norm_index: dict[str, str] = {}
    if name_set:
        for nm in name_set:
            norm_index.setdefault(_norm(nm), nm)

    def _resolve_name(raw: str) -> str | None:
        if raw in (name_set or set()):
            return raw
        key = _norm(raw)
        if not key:
            return None
        if key in norm_index:
            return norm_index[key]
        hits = [canon for k, canon in norm_index.items()
                if k and len(k) >= 2 and (k in key or key in k)]
        return hits[0] if len(hits) == 1 else None

    # 实体白名单：只提取 tier1 决策实体，避免把非决策实体的指标也抽进来
    entity_filter = ""
    if name_set:
        entity_filter = (
            "\n- ★ 实体白名单（只提取以下实体名，忽略名单外的任何实体）：\n  "
            + "、".join(sorted(name_set))
        )

    # Conditionally inject finance-specific rules only when relevant metrics exist
    finance_keys = {"cash_flow", "market_share", "supply_chain"}
    if any(m in metrics for m in finance_keys):
        finance_rules = (
            "- ★ 财务类指标特别规则：如果文本提到\"净亏损\"、\"运营现金流为负\"、\"现金流承压\"、\"现金流偏紧\"，"
            "该实体的 cash_flow 应低于 40（亏损企业再大也不可能现金流满分）\n"
            "- ★ 如果文本描述\"营收增长但持续亏损\"的模式，market_share 可高（<80），"
            "但 cash_flow 应低（<40），supply_chain 也不能满分（依赖单一工厂）"
        )
    else:
        finance_rules = ""

    prompt = _SEED_PROMPT.format(
        metrics_descriptions="\n".join(
            f"- {m}: {_METRIC_ANCHORS.get(m, '(无描述)')}" for m in metrics
        ),
        source=source[:max_chars],
        finance_rules=finance_rules,
        entity_filter=entity_filter,
    )

    from strategy_forge.core.config import config
    from strategy_forge.core.llm_client import Message
    try:
        resp = await client.chat_json(
            [Message(role="user", content=prompt)],
            system="你是战略数据提取器，只输出 JSON。",
            schema_name="seed_extract", temperature=0.1,
            max_tokens=config.deduction_seed_max_tokens,
        )
    except Exception as e:
        logger.warning("[SeedExtractor] LLM call failed: %s", e)
        return {}

    raw = _extract_text(resp)
    data = _parse_json(raw)
    # 兼容顶层数组：模型偶尔省略 {"entities": ...} 外壳，直接给出对象数组
    if isinstance(data, list):
        data = {"entities": data}
    if not isinstance(data, dict):
        logger.warning("[SeedExtractor] Failed to parse LLM output as JSON")
        return {}

    result: dict[str, dict[str, float]] = {}
    metrics_set = set(metrics)
    dropped_names: list[str] = []
    for entity in data.get("entities", []):
        if not isinstance(entity, dict):
            continue
        raw_name = str(entity.get("name", "")).strip()
        name = _resolve_name(raw_name) if name_set is not None else raw_name
        if name_set is not None and name is None:
            dropped_names.append(raw_name)
            continue  # 白名单外（且无法唯一匹配）的实体，跳过
        entity_metrics = entity.get("metrics", {})
        if not name or not isinstance(entity_metrics, dict):
            continue
        filtered = {}
        for m, v in entity_metrics.items():
            if m not in metrics_set:
                continue
            try:
                val = float(v)
                if val < 0 or val > 100:
                    val = max(0.0, min(100.0, val))
                filtered[m] = val
            except (TypeError, ValueError):
                continue
        if filtered:
            result[name] = filtered

    # P2-20: 0-1 比例值重标——LLM 有时按 0-1 比例输出指标（如 0.85 表示
    # 85%），旧版原样当 0.85 分写入初始指标（0-100 分制下几乎全 0 的开局，
    # 条件效应/淘汰判定全部失真）。保守判据：所有实体的所有提取值均
    # ≤1.0 时整体 ×100 重标并告警（混合量纲时不动，避免误伤）。
    _all_vals = [v for _em in result.values() for v in _em.values()]
    if _all_vals and all(v <= 1.0 for v in _all_vals):
        result = {name: {m: v * 100.0 for m, v in em.items()}
                  for name, em in result.items()}
        logger.warning("[SeedExtractor] 检测到 0-1 比例值（全部 ≤1.0），"
                       "已 ×100 重标为 0-100 分制")

    if dropped_names:
        logger.warning("[SeedExtractor] %d 个提取实体无法匹配白名单（已丢弃）: %s",
                       len(dropped_names), ", ".join(dropped_names[:10]))
    if name_set:
        missing = [nm for nm in name_set if nm not in result]
        if missing:
            logger.warning("[SeedExtractor] %d/%d 个白名单实体未被提取（将回退规则包默认值）: %s",
                           len(missing), len(name_set), ", ".join(sorted(missing)[:10]))

    logger.info("[SeedExtractor] Extracted %d entities with custom initial metrics", len(result))
    return result
