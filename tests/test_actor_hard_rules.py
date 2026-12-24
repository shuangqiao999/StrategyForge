"""P0 修复回归测试：非博弈主体硬规则（entity_registry._enforce_actor_hard_rules）。

背景：实测「黎巴嫩-以色列-美国三方框架协议」被 Layer2 LLM 误判 tier1，
生成智能体并带军力/支持率指标进入胜负裁决（win_score 排进前三），严重
损害裁决可信度。修复：LLM 分级/白名单/L3 之后增加确定性过滤——文档/
协议/事件类实体强制 DISCARD，白名单豁免无效。
"""
import pytest

from strategy_forge.engine.entity_registry import (
    EntityRegistry,
    RegisteredEntity,
    _enforce_actor_hard_rules,
    _is_non_actor,
)

# ─────────────────── _is_non_actor 判定 ───────────────────

@pytest.mark.parametrize("name", [
    "黎巴嫩-以色列-美国三方框架协议",   # 实测污染案例
    "停火协议", "和平协定", "巴黎条约", "互不侵犯公约",
    "G20峰会", "双边会谈", "首脑会议", "日内瓦谈判",
    "全面停火", "第23号法案", "联合声明", "共同公报",
    "组织宪章", "战略大纲", "备忘录", "议案草案",
])
def test_non_actor_names(name):
    assert _is_non_actor(name) is True


@pytest.mark.parametrize("name", [
    "中国", "美国", "以色列", "俄罗斯", "伊朗",
    "北约", "欧盟", "联合国", "美国最高法院", "中国台湾地区",
    "特朗普", "华为", "台积电", "胡塞武装",
])
def test_actor_names_not_flagged(name):
    assert _is_non_actor(name) is False


def test_non_actor_by_type():
    assert _is_non_actor("任意名称", "经济指标") is True
    assert _is_non_actor("任意名称", "军事装备") is True
    assert _is_non_actor("任意名称", "Event") is True
    assert _is_non_actor("任意名称", "国家") is False
    # 名称未命中但类型命中 → 仍拦截
    assert _is_non_actor("XYZ", "协议") is True


# ─────────────────── registry 级强制降级 ───────────────────

def _mk(name, etype="组织", tier=1, decision="KEEP", freq=10):
    return RegisteredEntity(id=f"id-{name}", name=name, type=etype, freq=freq,
                            decision=decision, reason="", tier=tier)


def test_hard_rule_discards_document_entity():
    reg = EntityRegistry()
    doc = _mk("黎巴嫩-以色列-美国三方框架协议", "组织", tier=1)
    actor = _mk("以色列", "国家", tier=1)
    reg.entities[doc.name] = doc
    reg.entities[actor.name] = actor
    reg.kept = 2
    reg.tier1_count = 2
    reg.discarded = 0

    n = _enforce_actor_hard_rules(reg)
    assert n == 1
    assert doc.decision == "DISCARD" and doc.tier == 3
    assert "硬规则" in doc.reason
    assert actor.decision == "KEEP" and actor.tier == 1
    assert reg.kept == 1 and reg.discarded == 1 and reg.tier1_count == 1
    assert [e.name for e in reg.get_tier1()] == ["以色列"]
    assert reg.discard_reasons.get("硬规则(非博弈主体)") == 1


def test_hard_rule_beats_whitelist():
    """白名单强制 tier1 的文档类实体同样被降级（白名单只保护真实主体）。"""
    reg = EntityRegistry()
    e = _mk("三方框架协议", "", tier=1)  # 模拟白名单覆盖后的状态
    e.reason = "白名单强制一级"
    reg.entities[e.name] = e
    reg.kept = 1
    reg.tier1_count = 1

    assert _enforce_actor_hard_rules(reg) == 1
    assert e.decision == "DISCARD"
    assert reg.get_tier1() == []


def test_hard_rule_leaves_tier3_and_discard_untouched():
    reg = EntityRegistry()
    bg = _mk("某会议", "事件", tier=3, decision="DISCARD")
    kept_t3 = _mk("背景协定", "协议", tier=3)  # L2 已判 tier3（非保留主体）
    reg.entities[bg.name] = bg
    reg.entities[kept_t3.name] = kept_t3
    reg.discarded = 1

    assert _enforce_actor_hard_rules(reg) == 0
    assert bg.tier == 3 and kept_t3.decision == "KEEP"  # 未动已弃用/非保留实体
    assert reg.discarded == 1


def test_hard_rule_idempotent():
    reg = EntityRegistry()
    e = _mk("停火协议", "", tier=1)
    reg.entities[e.name] = e
    reg.kept = 1
    reg.tier1_count = 1
    assert _enforce_actor_hard_rules(reg) == 1
    assert _enforce_actor_hard_rules(reg) == 0  # 二次执行无操作


def test_hard_rule_demotes_tier2_too():
    reg = EntityRegistry()
    e = _mk("联合声明", "", tier=2)
    reg.entities[e.name] = e
    reg.kept = 1
    reg.tier2_count = 1
    assert _enforce_actor_hard_rules(reg) == 1
    assert reg.get_tier2() == []
    assert reg.tier2_count == 0
