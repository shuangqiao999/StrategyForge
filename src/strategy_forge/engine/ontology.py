"""Phase 1: Ontology Generation — LLM defines entity/relation types from source material."""
from __future__ import annotations

import copy
import hashlib
import json
import logging
import re
from string import Template

from ._utils import extract_text
from .models import EntityTypeDef, Ontology, RelationTypeDef

logger = logging.getLogger(__name__)

_ontology_cache: dict[str, Ontology] = {}
# P3-3: LRU 容量上限——长驻进程按材料累积本体无淘汰；会话重跑/ensemble
# 多 run 复用同一材料，数十条足以覆盖，超出按插入序淘汰最旧
_ONTOLOGY_CACHE_MAX = 64

# 强制注入的拒收类型——无论 LLM 是否生成，下游 graph_builder 都需要这些类型
# 来正确分类"非决策实体"（否则 LLM 会把"非洲"归入"国家"）
_MANDATORY_DISCARD_TYPES = [
    EntityTypeDef("地理区域", "大洲、地区、海域、地形等地理概念，非决策主体"),
    EntityTypeDef("经济指标", "GDP、通胀率、贸易额、汇率等统计数据，非决策主体"),
    EntityTypeDef("军事装备", "武器系统、军舰、战机、导弹等，非决策主体"),
    EntityTypeDef("战略资源", "石油、稀土、粮食、矿产等战略物资，非决策主体"),
    EntityTypeDef("基础设施", "港口、管道、铁路、光缆等设施，非决策主体"),
]

_PROMPT = """你是一个知识本体专家。请分析以下文本，定义其中涉及的实体类型和关系类型。

## 输出 JSON 格式
```json
{
  "entities": [
    {"name": "实体类型名", "description": "描述该类型实体的特征", "properties": ["属性1", "属性2"]}
  ],
  "relations": [
    {"name": "关系名", "description": "关系含义", "from_type": "源实体类型", "to_type": "目标实体类型"}
  ]
}
```

## 规则
1. 实体类型不超过 10 种，关系类型不超过 15 种
2. 每种关系必须指定 from_type 和 to_type
3. 实体类型名和关系名使用中文命名，描述应当简洁精确
4. 只返回 JSON，不要解释
5. 关系类型应体现「盟友/对手」极性：优先用「结盟/同盟/安全承诺/合作/援助/支持」等盟友向，或「对抗/制裁/封锁/遏制/战争/威胁/冲突」等对手向的动词；避免只输出「签署协议」「影响」等无法判断敌友的中性词

## 示例（理解抽象粒度）
以下示例仅说明\"抽象到什么程度\"——具体类型必须根据你的文本内容来定义。

文本："A国与B国发生贸易争端，A国对B国商品加征25%关税，B国随后宣布限制稀土出口作为反制。"

正确粒度：
{"entities": [{"name": "国家", "description": "主权经济行为体", "properties": ["经济规模", "贸易政策"]}, {"name": "商品类别", "description": "受贸易政策影响的产品类型", "properties": ["关税税率", "所属行业"]}, {"name": "资源", "description": "战略物资", "properties": ["储量", "出口管制级别"]}], "relations": [{"name": "加征关税", "description": "对另一方的商品提高进口税率", "from_type": "国家", "to_type": "商品类别"}, {"name": "限制出口", "description": "以行政手段管控战略物资出境", "from_type": "国家", "to_type": "资源"}]}

过细（不推荐）：实体类型为\"A国\"、\"B国\"、\"稀土\"——每个具体名称都变成一个类型。
过粗（不推荐）：实体类型为\"参与者\"、\"物品\"——丢失了领域语义。

## 文本
$text"""


async def generate_ontology(text: str) -> Ontology:
    text_hash = hashlib.sha256(text[:8000].encode()).hexdigest()
    cached = _ontology_cache.get(text_hash)
    if cached is not None:
        logger.info("[Ontology] 缓存命中 (hash=%s...)", text_hash[:8])
        # P3-3: 返回深拷贝——缓存对象跨会话共享，下游就地修改
        # ontology.entities 会污染所有命中缓存的后续会话
        return copy.deepcopy(cached)

    from strategy_forge.core.llm_client import DeductionLLMClient as LLMClient
    from strategy_forge.core.llm_client import Message

    client = LLMClient()
    messages = [Message(role="user", content=Template(_PROMPT).substitute(text=text[:8000]))]
    system = "你是知识本体分析专家，只输出 JSON。"

    result: Ontology | None = None
    try:
        response = await client.chat_json(messages, system=system, schema_name="ontology_gen", temperature=0.1)
        content = extract_text(response)
        result = _parse_ontology(content)
    except Exception as e:
        logger.warning("[Deduction] Ontology LLM failed, using defaults: %s", e)
    if result is None:
        # P2-1 修复：LLM 瞬时故障/畸形 JSON 输出——回退默认本体但【不缓存】。
        # 旧版把兜底结果以材料 hash 写入缓存：LLM 恢复后，同材料的新会话
        # （重跑 / ensemble 多次 run / 新会话粘贴同段材料）命中缓存，永久
        # 静默使用默认本体、不再重试——一次瞬时故障使该材料在进程生命
        # 周期内所有后续推演本体退化（类型桶残缺 → 图谱/NER 质量无声劣化）。
        result = _default_ontology()
        _inject_mandatory_types(result)
        return result

    # 合并强制拒收类型（确保 graph_builder 有正确类型桶）
    _inject_mandatory_types(result)

    # 仅成功结果入缓存（P2-1）+ LRU 容量上限（P3-3）
    _ontology_cache[text_hash] = result
    while len(_ontology_cache) > _ONTOLOGY_CACHE_MAX:
        _ontology_cache.pop(next(iter(_ontology_cache)))
    return copy.deepcopy(result)


def _parse_ontology(raw: str) -> Ontology | None:
    """解析 LLM 本体输出；畸形 JSON/无实体时返回 None。

    P2-1: 旧版畸形输出静默返回 _default_ontology()，调用方无法区分
    "LLM 成功产出"与"解析失败兜底"→ 兜底结果被误缓存。现返回 None，
    由 generate_ontology 统一回退默认本体且不缓存。
    """
    json_match = re.search(r"\{[\s\S]*\}", raw)
    if not json_match:
        return None
    try:
        data = json.loads(json_match.group(0))
    except json.JSONDecodeError:
        return None

    entities = [
        EntityTypeDef(name=e["name"], description=e.get("description", ""),
                       properties=e.get("properties", []))
        for e in data.get("entities", [])[:10]
    ]
    relations = [
        RelationTypeDef(name=r["name"], description=r.get("description", ""),
                         from_type=r.get("from_type", ""), to_type=r.get("to_type", ""))
        for r in data.get("relations", [])[:15]
    ]
    return Ontology(entities=entities, relations=relations) if entities else None


def _inject_mandatory_types(ontology: Ontology) -> None:
    """向 ontology 注入拒收类型（若尚未包含），确保 graph_builder 有正确类型桶。

    P2-19: 旧版条件 `len(ontology.entities) < 10` 在 LLM 恰好产出 10 种
    类型（prompt 上限）时跳过注入 → 下游失去"地理区域/经济指标"等拒收
    类型桶，"非洲"之类非决策主体被硬套进博弈类型。改为"缺则补"：无论
    现有类型数量，强制类型缺失即注入。
    """
    existing = {e.name for e in ontology.entities}
    for mt in _MANDATORY_DISCARD_TYPES:
        if mt.name not in existing:
            ontology.entities.append(mt)
            existing.add(mt.name)
            logger.info("[Ontology] 注入强制类型: %s", mt.name)


def _default_ontology() -> Ontology:
    return Ontology(
        entities=[
            EntityTypeDef("Person", "参与事件的人物", ["role"]),
            EntityTypeDef("Organization", "组织/机构", ["type"]),
            EntityTypeDef("Event", "事件", ["date", "location"]),
            EntityTypeDef("Concept", "抽象概念/主题", []),
            EntityTypeDef("Location", "地点", []),
            EntityTypeDef("地理区域", "大洲、地区、海域等地理概念", []),
            EntityTypeDef("经济指标", "GDP、通胀率、贸易额等统计数据", []),
            EntityTypeDef("军事装备", "武器系统、军舰、战机等", []),
            EntityTypeDef("战略资源", "石油、稀土、粮食等战略物资", []),
            EntityTypeDef("基础设施", "港口、管道、铁路等设施", []),
        ],
        relations=[
            RelationTypeDef("works_for", "任职于", "Person", "Organization"),
            RelationTypeDef("involved_in", "参与事件", "Person", "Event"),
            RelationTypeDef("located_in", "位于", "Event", "Location"),
            RelationTypeDef("opposes", "反对/对抗", "Person", "Person"),
            RelationTypeDef("supports", "支持", "Person", "Person"),
        ],
    )
