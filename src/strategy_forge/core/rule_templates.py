"""领域规则包 — JSON 外部化 + 动态加载 + 缓存。

规则包以 JSON 文件存放在 data/rule/ 目录下：
  data/rule/rules.json           — 内置默认规则包（所有领域在一份文件）
  data/rule/custom/*.json        — 用户自定义规则包（上传 / 手动放置）

启动时自动加载；无文件时回退到 FALLBACK_RULES（与旧版 RULE_TEMPLATES 一致，保证向后兼容）。
"""
from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any

from .config import _get_data_dir

logger = logging.getLogger(__name__)

DEFAULT_RANGE = [0.0, 100.0]

# 最小硬编码兜底（与旧版 RULE_TEMPLATES 一致，确保降级安全）。
# 注意：tech/info_war/geo_strategy 旧版为 {"metrics": {名: {base, decay}}} 异构格式，
# 缺 actions/thresholds/initial_metrics/win_targets——rules.json 加载失败时这三域
# 实体指标全空、裁决返回 None。现统一为与其余域相同的格式（数值与 data/rule/rules.json
# 对应域一致），保证兜底路径与正常路径行为一致。
_FALLBACK_RULES: dict[str, dict[str, Any]] = {
    "military": {
        "name": "\u2694\ufe0f \u519b\u4e8b\u6218\u4e89",
        "domain": "military",
        "display_name": "\u519b\u4e8b\u6218\u4e89",
        "metrics": ["strength", "morale", "supply", "fatigue", "leadership"],
        "initial_metrics": {"strength": 100, "morale": 80, "supply": 90, "fatigue": 10, "leadership": 70},
        "thresholds": {"strength": 10, "morale": 10},
        "actions": ["attack", "defend", "invest", "maneuver", "diplomacy", "observe"],
        "self_effects": {
            "attack": {"strength": -12, "supply": -10, "fatigue": 8, "morale": 5},
            "defend": {"strength": -5, "morale": -3, "fatigue": 2, "supply": -2},
            "invest": {"supply": -15, "strength": 8, "morale": 5, "fatigue": -3},
            "maneuver": {"supply": -6, "fatigue": 5},
            "diplomacy": {"morale": 3, "supply": -2},
            "observe": {"fatigue": -4},
        },
        "target_effects": {
            "attack": {"strength": -18, "morale": -8, "supply": -5},
            "maneuver": {"morale": -3},
            "diplomacy": {"morale": 2},
        },
        "weather_modifiers": {
            "rain": {"morale": -5, "supply": -8},
            "snow": {"fatigue": 10, "supply": -12},
            "clear": {"morale": 3, "fatigue": -3},
        },
        "terrain_modifiers": {
            "mountain": {"fatigue": 8, "strength": -5},
            "plain": {"morale": 3},
            "forest": {"supply": 3, "strength": -3},
        },
    },
    "business": {
        "name": "\ud83d\udcca \u5546\u4e1a\u7ade\u4e89",
        "domain": "business",
        "display_name": "\u5546\u4e1a\u7ade\u4e89",
        "metrics": ["market_share", "cash_flow", "brand", "rnd", "morale"],
        "initial_metrics": {"market_share": 20, "cash_flow": 60, "brand": 60, "rnd": 50, "morale": 65},
        "thresholds": {"cash_flow": 10, "market_share": 5},
        "actions": ["price_war", "invest_rnd", "marketing", "expand", "partner", "observe"],
        "self_effects": {
            "price_war": {"cash_flow": -15, "market_share": 8, "brand": -5},
            "invest_rnd": {"cash_flow": -12, "rnd": 12, "morale": 3},
            "marketing": {"cash_flow": -8, "brand": 10, "market_share": 4},
            "expand": {"cash_flow": -18, "market_share": 6, "morale": -3},
            "partner": {"cash_flow": 5, "brand": 4},
            "observe": {"cash_flow": 2},
        },
        "target_effects": {
            "price_war": {"market_share": -10, "cash_flow": -6},
            "marketing": {"market_share": -4},
            "expand": {"market_share": -5},
        },
    },
    "politics": {
        "name": "\ud83c\udfdb\ufe0f \u653f\u6cbb\u535a\u5f08",
        "domain": "politics",
        "display_name": "\u653f\u6cbb\u535a\u5f08",
        "metrics": ["support_rate", "legislative_power", "intl_relations", "economy", "unity"],
        "initial_metrics": {"support_rate": 50, "legislative_power": 40, "intl_relations": 60, "economy": 55, "unity": 60},
        "thresholds": {"support_rate": 10},
        "actions": ["campaign", "legislate", "diplomacy", "reform", "attack_opponent", "observe"],
        "self_effects": {
            "campaign": {"support_rate": 10, "economy": -5, "unity": -3},
            "legislate": {"legislative_power": 8, "support_rate": -4},
            "diplomacy": {"intl_relations": 10, "support_rate": 2},
            "reform": {"economy": 10, "support_rate": -6, "unity": -4},
            "attack_opponent": {"support_rate": 3, "unity": -5},
            "observe": {"unity": 2},
        },
        "target_effects": {
            "attack_opponent": {"support_rate": -8, "unity": -5},
            "campaign": {"support_rate": -3},
            "legislate": {"legislative_power": -4},
        },
    },
    "ecology": {
        "name": "\ud83c\udf3f \u751f\u6001\u73af\u5883",
        "domain": "ecology",
        "display_name": "\u751f\u6001\u73af\u5883",
        "metrics": ["population", "resources", "pollution", "biodiversity", "stability"],
        "initial_metrics": {"population": 60, "resources": 70, "pollution": 20, "biodiversity": 65, "stability": 60},
        "thresholds": {"population": 10, "resources": 5},
        "actions": ["exploit", "conserve", "pollute_control", "expand_habitat", "compete", "observe"],
        "self_effects": {
            "exploit": {"resources": -15, "population": 8, "pollution": 10},
            "conserve": {"resources": 10, "biodiversity": 8, "population": -2},
            "pollute_control": {"pollution": -15, "resources": -8, "stability": 5},
            "expand_habitat": {"population": 10, "resources": -10},
            "compete": {"population": 5, "biodiversity": -5},
            "observe": {"stability": 2},
        },
        "target_effects": {
            "compete": {"population": -8, "resources": -5},
            "exploit": {"resources": -6},
        },
    },
    "urban": {
        "name": "\ud83c\udfd9\ufe0f \u57ce\u5e02\u89c4\u5212",
        "domain": "urban",
        "display_name": "\u57ce\u5e02\u89c4\u5212",
        "metrics": ["population", "employment", "infrastructure", "finance", "satisfaction"],
        "initial_metrics": {"population": 50, "employment": 60, "infrastructure": 50, "finance": 55, "satisfaction": 60},
        "thresholds": {"finance": 10, "satisfaction": 10},
        "actions": ["build_infra", "develop_industry", "welfare", "attract_talent", "regulate", "observe"],
        "self_effects": {
            "build_infra": {"finance": -15, "infrastructure": 12, "satisfaction": 5},
            "develop_industry": {"finance": -10, "employment": 10, "population": 5, "satisfaction": -2},
            "welfare": {"finance": -12, "satisfaction": 12},
            "attract_talent": {"finance": -8, "population": 8, "employment": 4},
            "regulate": {"satisfaction": -4, "finance": 5, "infrastructure": 2},
            "observe": {"finance": 2},
        },
        "target_effects": {
            "attract_talent": {"population": -6, "employment": -4},
            "develop_industry": {"population": -3},
        },
    },
    "tech": {
        "name": "🔬 科技竞赛",
        "domain": "tech",
        "display_name": "科技竞赛",
        "metrics": ["tech_lead", "chip_stock", "talent_pool", "patent_barrier", "commercialization"],
        "initial_metrics": {
            "tech_lead": 50,
            "chip_stock": 60,
            "talent_pool": 55,
            "patent_barrier": 45,
            "commercialization": 40,
        },
        "thresholds": {
            "tech_lead": 15,
            "chip_stock": 15,
            "talent_pool": 10,
            "patent_barrier": 10,
        },
        "actions": ["invest_rd", "export_control", "talent_war", "standards_battle", "observe", "intel_gather"],
        "self_effects": {
            "intel_gather": {
                "chip_stock": -8,
                "tech_lead": 2,
                "talent_pool": 1,
            },
            "invest_rd": {
                "chip_stock": -15,
                "tech_lead": 12,
                "talent_pool": 2,
                "patent_barrier": 3,
            },
            "export_control": {
                "chip_stock": -8,
                "commercialization": -10,
            },
            "talent_war": {
                "commercialization": -10,
                "talent_pool": 10,
            },
            "standards_battle": {
                "patent_barrier": 10,
                "commercialization": -6,
            },
            "observe": {
                "tech_lead": 1,
            },
        },
        "target_effects": {
            "export_control": {
                "chip_stock": -25,
                "tech_lead": -10,
                "commercialization": -5,
            },
            "talent_war": {
                "talent_pool": -10,
            },
            "standards_battle": {
                "commercialization": -8,
                "patent_barrier": -5,
            },
            "intel_gather": {
                "_intel_exposed": 1,
            },
        },
        "win_targets": {
            "metrics": {
                "tech_lead": 60,
                "commercialization": 50,
            },
            "threshold_logic": "all",
        },
    },
    "info_war": {
        "name": "📰 舆论信息战",
        "domain": "info_war",
        "display_name": "舆论信息战",
        "metrics": ["narrative_dominance", "public_trust", "polarization", "media_reach"],
        "initial_metrics": {
            "narrative_dominance": 50,
            "public_trust": 65,
            "polarization": 35,
            "media_reach": 50,
        },
        "thresholds": {
            "public_trust": 15,
            "narrative_dominance": 10,
        },
        "actions": ["propaganda", "fact_check", "leak_info", "framing_battle", "observe", "intel_gather"],
        "self_effects": {
            "intel_gather": {
                "media_reach": -8,
                "narrative_dominance": 3,
                "public_trust": -2,
            },
            "propaganda": {
                "narrative_dominance": 10,
                "polarization": 8,
                "public_trust": -5,
            },
            "fact_check": {
                "public_trust": 8,
                "polarization": -5,
                "narrative_dominance": -3,
            },
            "leak_info": {
                "narrative_dominance": -8,
                "polarization": 12,
                "public_trust": -10,
            },
            "framing_battle": {
                "narrative_dominance": 6,
                "media_reach": 8,
                "public_trust": -3,
            },
            "observe": {
                "media_reach": 2,
            },
        },
        "target_effects": {
            "propaganda": {
                "public_trust": -8,
            },
            "leak_info": {
                "public_trust": -12,
                "polarization": 10,
            },
            "framing_battle": {
                "public_trust": -6,
                "narrative_dominance": -4,
            },
            "intel_gather": {
                "_intel_exposed": 1,
            },
        },
        "win_targets": {
            "metrics": {
                "public_trust": 60,
                "narrative_dominance": 55,
            },
            "threshold_logic": "all",
        },
    },
    "geo_strategy": {
        "name": "🌐 大国博弈（跨域联动）",
        "domain": "geo_strategy",
        "display_name": "大国博弈",
        "metrics": ["strength", "morale", "supply", "fatigue", "cash_flow", "supply_chain", "support_rate", "intl_relations", "unity", "tech_lead", "public_trust", "polarization", "energy_resource", "grain_resource", "global_reputation", "alliance_trust", "talent_pool"],
        "initial_metrics": {
            "strength": 100,
            "morale": 75,
            "supply": 85,
            "fatigue": 10,
            "cash_flow": 65,
            "supply_chain": 70,
            "support_rate": 55,
            "intl_relations": 60,
            "unity": 55,
            "tech_lead": 50,
            "public_trust": 65,
            "polarization": 35,
            "energy_resource": 70,
            "grain_resource": 65,
            "global_reputation": 60,
            "alliance_trust": 50,
            "talent_pool": 50,
        },
        "thresholds": {
            "strength": 15,
            "morale": 20,
            "supply": 10,
            "cash_flow": 10,
            "supply_chain": 15,
            "support_rate": 15,
            "unity": 10,
            "tech_lead": 15,
            "public_trust": 15,
            "energy_resource": 15,
            "grain_resource": 10,
            "global_reputation": 15,
            "alliance_trust": 10,
        },
        "actions": [
            "military_offensive",
            "economic_mobilization",
            "diplomatic_engagement",
            "tech_investment",
            "domestic_propaganda",
            "trade_warfare",
            "defensive_buildup",
            "observe",
            "intel_gather",
            {
                "name": "tech_sanctions_with_narrative",
                "description": "技术封锁+国际舆论污名化",
            },
            {
                "name": "military_deterrence_with_diplomacy",
                "description": "军事威慑+外交斡旋对冲",
            },
            {
                "name": "energy_hostage_diplomacy",
                "description": "能源供应+技术置换+外交捆绑",
            },
            {
                "name": "trade_blockade_with_talent_war",
                "description": "贸易封锁+高端人才争夺",
            },
        ],
        "self_effects": {
            "intel_gather": {
                "cash_flow": -12,
                "supply": -6,
                "fatigue": 4,
                "tech_lead": 2,
            },
            "military_offensive": {
                "strength": -15,
                "supply": -12,
                "fatigue": 10,
                "morale": -5,
                "cash_flow": -12,
                "supply_chain": -5,
                "support_rate": 5,
                "intl_relations": -12,
                "unity": 4,
            },
            "economic_mobilization": {
                "cash_flow": -12,
                "supply_chain": 12,
                "strength": 5,
                "morale": 3,
                "support_rate": -2,
                "unity": -1,
            },
            "diplomatic_engagement": {
                "intl_relations": 12,
                "cash_flow": 3,
                "fatigue": 6,
                "support_rate": -2,
                "public_trust": -1,
            },
            "tech_investment": {
                "cash_flow": -20,
                "tech_lead": 12,
                "strength": 5,
                "supply_chain": 3,
            },
            "domestic_propaganda": {
                "support_rate": 8,
                "unity": 3,
                "morale": 5,
                "public_trust": -5,
                "polarization": 6,
                "intl_relations": -3,
            },
            "trade_warfare": {
                "cash_flow": -8,
                "supply_chain": 10,
                "support_rate": 6,
                "intl_relations": -12,
                "public_trust": -4,
                "polarization": 4,
            },
            "defensive_buildup": {
                "strength": 3,
                "supply": -5,
                "fatigue": -2,
                "morale": 5,
                "cash_flow": -8,
                "support_rate": 2,
            },
            "observe": {
                "fatigue": -5,
                "morale": 1,
                "unity": 1,
                "public_trust": 1,
            },
            "tech_sanctions_with_narrative": {
                "tech_lead": 8,
                "talent_pool": 6,
                "cash_flow": -6,
                "public_trust": 5,
                "intl_relations": -12,
                "global_reputation": -8,
                "supply_chain": -4,
            },
            "military_deterrence_with_diplomacy": {
                "strength": 5,
                "morale": 8,
                "intl_relations": 10,
                "cash_flow": -4,
                "supply": -8,
                "fatigue": 3,
            },
            "energy_hostage_diplomacy": {
                "energy_resource": 12,
                "cash_flow": 10,
                "intl_relations": 8,
                "global_reputation": -5,
                "alliance_trust": -4,
                "tech_lead": 4,
            },
            "trade_blockade_with_talent_war": {
                "cash_flow": -8,
                "supply_chain": -6,
                "talent_pool": 8,
                "tech_lead": 6,
                "intl_relations": -8,
                "global_reputation": -6,
            },
        },
        "target_effects": {
            "military_offensive": {
                "strength": -20,
                "morale": -12,
                "supply": -8,
                "supply_chain": -10,
                "cash_flow": -8,
                "intl_relations": -5,
                "public_trust": -4,
            },
            "trade_warfare": {
                "supply_chain": -25,
                "cash_flow": -12,
                "support_rate": -6,
                "intl_relations": -8,
                "tech_lead": -5,
            },
            "domestic_propaganda": {
                "public_trust": -6,
                "intl_relations": -3,
            },
            "diplomatic_engagement": {
                "intl_relations": 3,
            },
            "intel_gather": {
                "_intel_exposed": 1,
            },
        },
        "win_targets": {
            # 阈值校准（与 rules.json 同步）：support_rate/unity 60→58。
            # 初值 55，30 轮实测 0/17 达标、最高 win_score=0.987 反推社交
            # 指标≈58.8；58 踮脚可及（domestic_propaganda 单次 +8/+3），
            # 不取 55（judge 为 >= 语义，开局即达标退化）。
            "metrics": {
                "strength": 60,
                "support_rate": 58,
                "unity": 58,
            },
            "threshold_logic": "all",
        },
    },
}

# ── 动态加载缓存 ──
_RULE_CACHE: dict[str, dict[str, Any]] = {}
_rules_loaded_from_file: bool = False


def _load_json_file(path: Path) -> dict[str, dict[str, Any]] | None:
    """加载单个 JSON 文件，返回 domain→rule 映射。"""
    try:
        data = json.loads(path.read_text("utf-8"))
    except Exception:
        logger.debug("[rule_templates] 无法加载 %s，跳过", path)
        return None
    if not isinstance(data, dict):
        logger.debug("[rule_templates] %s 顶层不是对象，跳过", path)
        return None
    # 格式一：单域包 {"domain": "...", "metrics": [...], ...}（顶层自身即规则）
    dom = data.get("domain")
    if isinstance(dom, str) and dom:
        if "name" not in data:
            data["name"] = data.get("display_name", dom)
        return {dom: data}
    # 格式二：多域包 {domain_key: {...}, ...}。逐键校验：非法顶层键
    # （如用户自定义包携带 "_comment"/"_version" 等元信息）跳过并告警，
    # 合法域照常加载——旧版 all() 一票否决会导致整文件被拒、全量回退兜底。
    rules: dict[str, dict[str, Any]] = {}
    for k, v in data.items():
        if not (isinstance(v, dict) and ("domain" in v or "metrics" in v)):
            logger.warning("[rule_templates] %s 跳过非法顶层键: %s", path.name, k)
            continue
        dom = v.get("domain", k)
        if "name" not in v:
            v["name"] = v.get("display_name", dom)
        rules[dom] = v
    return rules or None


def reload_rules() -> None:
    """扫描内置与自定义规则包。

    打包环境：
      FORGE_RULE_DIR  → 内置规则（安装目录，只读，随安装包更新）
      FORGE_DATA_DIR  → 用户自定义规则 (data/rule/custom/)，持久化、卸载不丢
    开发环境（FORGE_RULE_DIR 未设置）：回退到单一 data/rule/ 目录。
    """
    global _RULE_CACHE, _rules_loaded_from_file
    try:
        data_dir = _get_data_dir()
    except Exception:
        logger.warning("[rule_templates] 无法确定数据目录，使用兜底规则")
        _RULE_CACHE = dict(_FALLBACK_RULES)
        _rules_loaded_from_file = False
        return

    import os
    rule_root = os.getenv("FORGE_RULE_DIR", "")
    loaded: dict[str, dict[str, Any]] = {}
    if rule_root:
        bundle_dir = Path(rule_root)
        if bundle_dir.is_dir():
            # 1) 内置规则包（安装包提供）
            default_file = bundle_dir / "rules.json"
            if default_file.exists():
                rules = _load_json_file(default_file)
                if rules:
                    loaded.update(rules)
                    logger.info("[rule_templates] 加载内置规则(FORGE_RULE_DIR): %d 个领域", len(rules))
    else:
        # 开发模式：回退到 data/rule/
        bundle_dir = data_dir / "rule"
        if bundle_dir.is_dir():
            default_file = bundle_dir / "rules.json"
            if default_file.exists():
                rules = _load_json_file(default_file)
                if rules:
                    loaded.update(rules)
                    logger.info("[rule_templates] 加载内置规则(data/rule): %d 个领域", len(rules))
    # 2) 用户自定义规则（持久化目录，卸载不丢）
    custom_dir = data_dir / "rule" / "custom"
    if custom_dir.is_dir():
        for f in sorted(custom_dir.glob("*.json")):
            rules = _load_json_file(f)
            if rules:
                conflicts = [k for k in rules if k in loaded]
                if conflicts:
                    logger.warning("[rule_templates] 自定义规则覆盖内置: %s → %s",
                                   f.name, ", ".join(conflicts))
                loaded.update(rules)
                logger.info("[rule_templates] 加载自定义规则: %s", f.name)

    if loaded:
        _RULE_CACHE = loaded
        _rules_loaded_from_file = True
        _apply_inheritance()
    else:
        _RULE_CACHE = dict(_FALLBACK_RULES)
        _rules_loaded_from_file = False


def get_template(domain: str) -> dict[str, Any] | None:
    return _RULE_CACHE.get(domain)


def _deep_merge(base: dict, child: dict) -> dict:
    """深度合并：child 覆盖 base 的同名字段。**不修改 base/child 的任何嵌套对象**。

    - actions：并集去重（子域继承祖先全部动作）。
    - metrics / initial_metrics：白名单覆盖（子域显式定义即整体覆盖，避免跨域指标污染）。
    - ode_engine：equations/params 字典级合并，但必须重建新 dict——旧版原地
      改写 `result[key]["equations"]`，而 result 是 base 的**浅拷贝**，其
      ode_engine 与祖先缓存是同一对象 → 构建 geo 模板时 military 缓存被永久
      污染（strength 混入 geo 的 logistic 方程，进程级生效）。
    """
    result = dict(base)
    for key, val in child.items():
        if key == "actions" and key in result:
            # 并集去重：保留 base 中的项，child 中的同名项覆盖
            base_items = {item if isinstance(item, str) else item.get("name", item): item
                          for item in result[key]}
            child_items = {item if isinstance(item, str) else item.get("name", item): item
                            for item in val}
            merged = list(base_items.values())
            for ck, cv in child_items.items():
                if ck in base_items:
                    # 覆盖同名项
                    for i, item in enumerate(merged):
                        if (isinstance(item, str) and item == ck) or (
                            isinstance(item, dict) and item.get("name") == ck):
                            merged[i] = cv
                            break
                else:
                    merged.append(cv)
            result[key] = merged
        elif key in ("metrics", "initial_metrics", "elimination", "win_targets"):
            # 白名单覆盖：子域显式给出即整体覆盖，不做并集/递归合并。
            # elimination/win_targets 同样整体覆盖：其 weights/hard_core/metrics
            # 引用域内特定指标，递归合并会把祖先域的键混入子域配置
            # （如 tech 的 chip_stock 混入 geo_strategy 的 elimination），
            # 产生幽灵权重与初值误判出局。
            result[key] = val
        elif key == "ode_engine" and key in result:
            # 不可变写法：重建新 ode_engine dict，绝不原地改写 base 侧对象
            _base_ode = result[key] if isinstance(result[key], dict) else {}
            _child_ode = val if isinstance(val, dict) else {}
            result[key] = {
                **_base_ode,
                "equations": {**_base_ode.get("equations", {}),
                               **_child_ode.get("equations", {})},
                "params": {**_base_ode.get("params", {}),
                            **_child_ode.get("params", {})},
            }
        elif isinstance(val, dict) and isinstance(result.get(key), dict):
            result[key] = _deep_merge(result[key], val)
        else:
            result[key] = val
    return result


def _apply_inheritance() -> None:
    """后处理：对标记了 inherited_from 的域，从祖先域合并规则。

    按继承图拓扑排序处理（祖先先于后代）：多级继承 A←B←C 若按加载序先处理
    A，A 合并到的是 B 的"未继承 C"模板，静默丢失祖父域配置。成环域告警后
    按原序处理（尽力合并，不阻塞加载）。
    """
    import copy as _copy
    from collections import deque

    def _ancestors_of(tpl: dict) -> list[str]:
        ancestors = tpl.get("inherited_from", [])
        if not ancestors and tpl.get("extends"):
            ancestors = [tpl["extends"]]
        return [a for a in ancestors if isinstance(a, str)]

    # Kahn 拓扑排序（同批内保持插入序，结果稳定）
    indegree: dict[str, int] = dict.fromkeys(_RULE_CACHE, 0)
    dependents: dict[str, list[str]] = {d: [] for d in _RULE_CACHE}
    for domain, tpl in _RULE_CACHE.items():
        for anc in _ancestors_of(tpl):
            if anc not in _RULE_CACHE:
                continue  # 未知祖先：合并阶段自然跳过（既有行为）
            indegree[domain] += 1
            dependents[anc].append(domain)
    queue = deque(d for d in _RULE_CACHE if indegree[d] == 0)
    order: list[str] = []
    while queue:
        d = queue.popleft()
        order.append(d)
        for dep in dependents[d]:
            indegree[dep] -= 1
            if indegree[dep] == 0:
                queue.append(dep)
    if len(order) < len(_RULE_CACHE):
        cyclic = [d for d in _RULE_CACHE if d not in set(order)]
        logger.warning("[RuleTemplates] 检测到继承环，以下域按原序尽力合并: %s", cyclic)
        order.extend(cyclic)

    for domain in order:
        tpl = _RULE_CACHE[domain]
        ancestors = _ancestors_of(tpl)
        if not ancestors:
            continue
        merged = {}
        for ancestor in ancestors:
            base = _RULE_CACHE.get(ancestor)
            if base:
                # deepcopy 切断与祖先缓存的嵌套对象别名（双保险：即使
                # _deep_merge 某分支意外共享引用，也不会回写污染祖先缓存）
                merged = _deep_merge(merged, _copy.deepcopy(base))
        if merged:
            # 子域自身配置最后合并，覆盖祖先
            _RULE_CACHE[domain] = _deep_merge(merged, tpl)
            # 清理 inherited_from 标记（不再需要）
            _RULE_CACHE[domain].pop("inherited_from", None)
            _RULE_CACHE[domain].pop("extends", None)
            logger.info("[RuleTemplates] %s 继承了 %d 个祖先域: %s",
                        domain, len(ancestors), ", ".join(ancestors))


def list_domains() -> list[dict[str, str]]:
    """供前端下拉使用的领域清单（仅返回从 JSON 文件加载成功的规则包）。"""
    if not _rules_loaded_from_file:
        return []
    def _safe(s: str) -> str:
        return "".join(ch if ord(ch) < 0xD800 or ord(ch) > 0xDFFF else "?" for ch in s)
    return [{"domain": k, "name": _safe(v.get("name", v.get("display_name", k)))}
            for k, v in _RULE_CACHE.items()]


_DOMAIN_PROMPTS: dict[str, dict[str, str]] = {}


def reload_domain_prompts() -> None:
    global _DOMAIN_PROMPTS
    rule_dir = os.environ.get("FORGE_RULE_DIR")
    if rule_dir:
        path = Path(rule_dir) / "domain_prompts.json"
    else:
        path = Path(__file__).resolve().parent.parent.parent.parent / "data" / "rule" / "domain_prompts.json"
    if not path.exists():
        alt = Path(_get_data_dir()) / "rule" / "domain_prompts.json"
        if alt.exists():
            path = alt
    try:
        data = json.loads(path.read_text("utf-8"))
        if isinstance(data, dict):
            # Filter out metadata keys like "_comment"
            # P2-2 修复：只滤 _comment——旧版 startswith("_") 连 "_default"
            # 一并滤掉，get_domain_prompt 的 "_default" 兜底链恒死
            # （未匹配域永远拿到空 prompt，域感知提示词静默失效）
            prompts = {k: v for k, v in data.items()
                       if k != "_comment" and isinstance(v, dict)}
            if prompts:
                _DOMAIN_PROMPTS.clear()
                _DOMAIN_PROMPTS.update(prompts)
                logger.info("[RuleTemplates] Loaded domain prompts: %d domains", len(_DOMAIN_PROMPTS))
    except Exception as e:
        logger.warning("[RuleTemplates] Failed to load domain_prompts.json: %s", e)


def get_domain_prompt(domain: str, key: str) -> str:
    val = _DOMAIN_PROMPTS.get(domain, {}).get(key, "")
    if not val:
        val = _DOMAIN_PROMPTS.get("_default", {}).get(key, "")
    return val


# ── 模块加载即初始化 ──
reload_rules()
reload_domain_prompts()
