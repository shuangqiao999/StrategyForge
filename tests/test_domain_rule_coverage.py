"""域规则覆盖回归测试：rules.json 域 ↔ domain_prompts.json ↔ layer3_config.yaml 三方对齐。

背景：layer3_config.yaml 旧版仅 geo_strategy/novel/business/politics 有专属段，
military/ecology/urban/tech/info_war 执行 Layer3 时经 _load_layer3_config 回退到
geo_strategy 默认提示词（"军队默认降级/人物归入国家"的地缘框架），与各自域 L2
规则矛盾——与 politics 域旧缺陷（L3 落入地缘默认提示词 → 法定职权人物被再降级
→ 推演无结果）同类。domain_prompts.json 的 l3_downgrade_rules 亦有多域残留
"tier1"/"tier2" 裸占位符。

核心契约：
1. rules.json 全部域在 domain_prompts.json 有 7 键完整条目
2. l3_downgrade_rules 无裸 tier1/tier2 占位符（全 11 域）
3. rules.json 全部域在 layer3_config.yaml 有专属 system_prompt 段
4. _load_layer3_config(domain) 返回域专属提示词，不回退地缘默认（geo 污染防护）

全离线可跑（不触 LLM/嵌入服务）。
"""
import json
import os
import sys

import yaml

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

os.environ.setdefault("FORGE_PROVIDER", "lmstudio")
os.environ.setdefault("FORGE_EMBED_PROVIDER", "lmstudio")

_REPO_RULE_DIR = os.path.abspath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "rule")
)
os.environ["FORGE_RULE_DIR"] = _REPO_RULE_DIR

from strategy_forge.engine.entity_registry import _load_layer3_config

with open(os.path.join(_REPO_RULE_DIR, "rules.json"), encoding="utf-8") as _f:
    _RULES = json.load(_f)
with open(os.path.join(_REPO_RULE_DIR, "domain_prompts.json"), encoding="utf-8") as _f:
    _DOMAIN_PROMPTS = json.load(_f)
with open(os.path.join(_REPO_RULE_DIR, "layer3_config.yaml"), encoding="utf-8") as _f:
    _LAYER3 = yaml.safe_load(_f)

# 各域 L3 提示词的特征短语（域专属开头，互不出现于他域提示词）
_DOMAIN_MARKERS = {
    "politics": "政治域",
    "business": "商业竞争",
    "military": "军事域",
    "ecology": "生态域",
    "urban": "城市域",
    "tech": "科技域",
    "info_war": "信息战域",
    "geo_strategy": "地缘战略",
}

_REQUIRED_KEYS = [
    "agent_domain_role",
    "intel_extra_rules",
    "l2_entity_rules",
    "l2_tier_table",
    "l3_redundancy_rules",
    "l3_downgrade_rules",
    "strategic_context",
]


def test_rules_domains_have_full_prompts():
    """契约1：rules.json 每域在 domain_prompts.json 有 7 键完整条目。"""
    for dom in _RULES:
        entry = _DOMAIN_PROMPTS.get(dom)
        assert entry is not None, f"domain_prompts.json 缺域 {dom}"
        for k in _REQUIRED_KEYS:
            assert (entry.get(k) or "").strip(), f"{dom} 缺 {k}"


def test_no_placeholder_downgrade_rules():
    """契约2：l3_downgrade_rules 无裸 tier1/tier2 占位符（全 11 域）。"""
    for dom, entry in _DOMAIN_PROMPTS.items():
        if dom.startswith("_"):
            continue
        val = (entry.get("l3_downgrade_rules") or "").strip()
        assert val not in ("tier1", "tier2"), f"{dom} l3_downgrade_rules 仍是占位符 {val!r}"


def test_layer3_yaml_covers_all_rule_domains():
    """契约3：rules.json 每域在 layer3_config.yaml 有专属 system_prompt 段。"""
    for dom in _RULES:
        cfg = _LAYER3.get(dom)
        assert isinstance(cfg, dict), f"layer3_config.yaml 缺域段 {dom}"
        assert (cfg.get("system_prompt") or "").strip(), f"{dom} 缺 system_prompt"


def test_load_layer3_config_domain_specific():
    """契约4：_load_layer3_config 返回域专属提示词，不回退地缘默认。"""
    for dom, marker in _DOMAIN_MARKERS.items():
        cfg = _load_layer3_config(dom)
        sp = cfg.get("system_prompt") or ""
        assert marker in sp, f"{dom} L3 提示词缺域特征 {marker!r}（疑似回退到他域）"
        if dom != "geo_strategy":
            assert "地缘战略冗余检测专家" not in sp, f"{dom} L3 提示词被地缘默认污染"
