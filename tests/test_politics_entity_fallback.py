"""政治域实体兜底分支回归测试（「维东国之变」种子实体方差根因）。

背景：「维东国之变」政治种子以个人权力斗争为主线（总统昏迷→继承争夺），
旧规则把人物一律降 tier2（决策=政党决策），智能体工厂只生成
「维东共和国/国家复兴党」两个实体甚至一个，推演空转无结果；且
Layer3 LLM 失败（HTTPStatusError）后兜底规则机械套用地缘域
"人物→国家"映射，与 LLM 路径产生判定分叉（同一材料时多时少）。

核心契约：
1. `_fallback_classify(domain="politics")`：职位职权人物（总统/总理/
   法院院长/党魁等）→ tier1；普通人物照旧降 tier2；职能部门仍 DISCARD；
   非政治域行为不变（回归防护）
2. `_resolve_hierarchy(domain="politics")`：不做"人物归入国家"机械丢弃
3. `_promote_if_no_tier1`：无 tier1 时晋升最高频 tier2（零智能体安全网）；
   有 tier1 不动作
4. build_registry 无 LLM 兜底路径端到端（domain="politics"）：职位职权
   人物进入 get_tier1()（= 智能体来源）

全离线可跑（不触 LLM/嵌入服务）。
"""
import asyncio
import os
import sys
from types import SimpleNamespace

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

os.environ.setdefault("FORGE_PROVIDER", "lmstudio")
os.environ.setdefault("FORGE_EMBED_PROVIDER", "lmstudio")
os.environ["FORGE_LLM_REVIEW"] = "1"
_REPO_RULE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "rule")
os.environ["FORGE_RULE_DIR"] = os.path.abspath(_REPO_RULE_DIR)

from strategy_forge.engine.entity_registry import (
    EntityRegistry,
    RegisteredEntity,
    _fallback_classify,
    _has_political_office,
    _promote_if_no_tier1,
    _resolve_hierarchy,
    build_registry,
)

# ── 测试基础设施 ────────────────────────────────────────────────────────────

class _FakeGraph:
    """只实现公开 query() API 的假图（同 test_classification_regression）。"""
    NODE_TABLE = "Entity"

    def __init__(self, rows):
        self._rows = rows
        self.queries = []

    def query(self, cypher, params=None):
        self.queries.append(cypher)
        return self._rows


def _reg_of(entities: list[RegisteredEntity]) -> EntityRegistry:
    reg = EntityRegistry()
    for e in entities:
        reg.entities[e.name] = e
    reg.total = len(entities)
    reg.kept = sum(1 for e in entities if e.decision == "KEEP")
    return reg


# ── 1. 职位职权词判定 ───────────────────────────────────────────────────────

def test_has_political_office():
    assert _has_political_office("李振国", "内阁总理，总统职权第一顺位代行人")
    assert _has_political_office("张正源", "宪法法院院长")
    assert _has_political_office("金明哲", "民主变革阵线主席")  # 职权词在描述中
    assert _has_political_office("某将军", "")
    assert not _has_political_office("孙丽", "负责意识形态宣传")
    assert not _has_political_office("", "")
    # 已知取舍（降级模式）：描述含职权词子串即命中——无 LLM 时无法区分
    # "担任总统"与"报道了总统选举"，宁可多保留（over-keep）也不 0 智能体
    assert _has_political_office("某记者", "报道了总统选举")

    # 审查补全：元首/君主制职权词（politics L3 提示词明列"代国家元首/政府首脑"）
    assert _has_political_office("某国王", "")
    assert _has_political_office("某某", "宪法规定的国家元首")
    assert _has_political_office("某首相", "")
    assert _has_political_office("某总书记", "")
    # "苏丹"因国名歧义（国家/职权词同形）不配职权词
    assert not _has_political_office("某记者", "报道了苏丹选举")


# ── 2. 兜底分类：政治域职权人物 tier1 ──────────────────────────────────────

def test_fallback_politics_office_persons_tier1():
    ents = [
        RegisteredEntity(name="维东共和国", type="国家", freq=30),
        RegisteredEntity(name="国家复兴党", type="组织", freq=20),
        RegisteredEntity(name="李振国", type="人物", freq=15,
                         rich_description="内阁总理，宪法规定的总统职权第一顺位代行人"),
        RegisteredEntity(name="张正源", type="人物", freq=8,
                         rich_description="宪法法院院长，权力继承合法性最终裁决者"),
        RegisteredEntity(name="金明哲", type="人物", freq=12,
                         rich_description="民主变革阵线主席"),
        RegisteredEntity(name="孙丽", type="人物", freq=6,
                         rich_description="党内意识形态负责人"),
        RegisteredEntity(name="国防部", type="组织", freq=8),
    ]
    reg = _reg_of(ents)
    _fallback_classify(reg, ents, domain="politics")
    by_name = {e.name: e for e in ents}
    # 职位职权人物 → tier1（智能体来源，核心回归）
    assert by_name["李振国"].tier == 1 and by_name["李振国"].decision == "KEEP"
    assert by_name["张正源"].tier == 1
    assert by_name["金明哲"].tier == 1
    assert "职权" in by_name["李振国"].reason
    # 国家/政党 → tier1
    assert by_name["维东共和国"].tier == 1
    assert by_name["国家复兴党"].tier == 1
    # 普通人物（无职权词）→ tier2（保留但不生成智能体）
    assert by_name["孙丽"].tier == 2
    # 职能部门仍排除（政治域不豁免 P1-B2 规则）
    assert by_name["国防部"].decision == "DISCARD"
    tier1_names = {e.name for e in reg.get_tier1()}
    assert {"李振国", "张正源", "金明哲", "维东共和国", "国家复兴党"} <= tier1_names
    assert "国防部" not in tier1_names and "孙丽" not in tier1_names


def test_fallback_default_domain_unaffected():
    """非政治域行为不变：纯头衔人物至多 tier2（既有 geo 契约回归防护）。"""
    ents = [
        RegisteredEntity(name="总统", type="人物", freq=6),
        RegisteredEntity(name="蓝国", type="国家", freq=10),
    ]
    reg = _reg_of(ents)
    _fallback_classify(reg, ents)  # 不传 domain → 默认行为
    by_name = {e.name: e for e in ents}
    assert by_name["总统"].tier == 2, "非政治域：纯头衔人物不得升 tier1"
    assert by_name["蓝国"].tier == 1


# ── 3. 兜底层级修正：政治域不做"人物归入国家"丢弃 ──────────────────────────

def test_resolve_hierarchy_politics_keeps_persons():
    from strategy_forge.engine.entity_registry import _PERSON_COUNTRY
    assert "特朗普" in _PERSON_COUNTRY, "内置人物-国家映射缺失，测试前提失效"
    # 政治域：人物保留（独立博弈主体）
    reg = _reg_of([
        RegisteredEntity(name="美国", type="国家", freq=10, decision="KEEP", tier=1),
        RegisteredEntity(name="特朗普", type="人物", freq=5, decision="KEEP", tier=2),
    ])
    _resolve_hierarchy(reg, domain="politics")
    assert reg.entities["特朗普"].decision == "KEEP", \
        "政治域：LLM 失败兜底不得机械把人物归入国家丢弃"
    # 对照：默认域仍按旧规则丢弃（回归防护）
    reg2 = _reg_of([
        RegisteredEntity(name="美国", type="国家", freq=10, decision="KEEP", tier=1),
        RegisteredEntity(name="特朗普", type="人物", freq=5, decision="KEEP", tier=2),
    ])
    _resolve_hierarchy(reg2)
    assert reg2.entities["特朗普"].decision == "DISCARD"


# ── 4. 零智能体安全网 ───────────────────────────────────────────────────────

def test_promote_if_no_tier1_noop_when_tier1_exists():
    e1 = RegisteredEntity(name="A", type="人物", freq=9, decision="KEEP", tier=1)
    e2 = RegisteredEntity(name="B", type="人物", freq=5, decision="KEEP", tier=2)
    reg = _reg_of([e1, e2])
    reg.tier1_count = 1
    reg.tier2_count = 1
    _promote_if_no_tier1(reg)
    assert e1.tier == 1 and e2.tier == 2, "已有 tier1 时不得动作"


def test_promote_if_no_tier1_promotes_top_freq():
    e3 = RegisteredEntity(name="C", type="人物", freq=3, decision="KEEP", tier=2)
    e4 = RegisteredEntity(name="D", type="人物", freq=7, decision="KEEP", tier=2)
    reg = _reg_of([e3, e4])
    reg.tier2_count = 2
    msgs: list[str] = []
    _promote_if_no_tier1(reg, log_fn=lambda p, m: msgs.append(m))
    assert e4.tier == 1 and e3.tier == 2, "应晋升最高频 tier2"
    assert reg.tier1_count == 1 and reg.tier2_count == 1
    assert msgs and "兜底晋升" in msgs[0]
    assert "兜底晋升" in e4.reason


def test_promote_if_no_tier1_empty_registry_safe():
    reg = EntityRegistry()
    _promote_if_no_tier1(reg)  # 无 tier1 也无 tier2 → 不动作、不崩溃
    assert reg.tier1_count == 0


# ── 5. 端到端：无 LLM 兜底路径 + politics 域 ───────────────────────────────

def test_build_registry_no_llm_politics_end_to_end():
    rows = [
        ["k1", "维东共和国", "国家", "议会制共和国"],
        ["k2", "李振国", "人物", "内阁总理，宪法规定的总统职权第一顺位代行人"],
        ["k3", "国防部", "组织", "军事职能部门"],
    ]
    pre = SimpleNamespace(result=SimpleNamespace(
        entity_frequencies={"维东共和国": 30, "李振国": 15, "国防部": 8},
        entity_aliases={},
    ))
    reg = asyncio.run(build_registry(_FakeGraph(rows), preprocessor=pre,
                                     source_material="", domain="politics"))
    tier1_names = {e.name for e in reg.get_tier1()}
    assert tier1_names == {"维东共和国", "李振国"}, f"无 LLM 政治域兜底 tier1 错误: {tier1_names}"
    assert reg.entities["国防部"].decision == "DISCARD"
