# -*- coding: utf-8 -*-
"""P1-B2 回归测试：实体分类流水线（mock LLM 固定输出，全离线）。

背景（审计）：6 个坏文件防护的「国防部/总统变成 agent」类回归无任何自动化
防护；`_fallback_classify` 兜底路径本身无部门排除；旧期望与现设计冲突不能
直接复活。本文件按现架构（Layer1 归一化 → Layer2 tier 判定 → Layer3 交叉
裁决 → get_tier1() → agent_factory 仅 tier1 生成智能体）补离线测试。

核心契约：
- 只有 tier1 且 KEEP 的实体进入 get_tier1() → 成为博弈智能体
- tier2 保留但不生成智能体；tier3 → DISCARD
- 职能部门（国防部等）无论走 LLM 路径还是兜底路径都不得成为 tier1

覆盖：
1. LLM 路径：L2 判 tier3 的职能部门永不进 get_tier1()；tier1 国家正常进入
2. L2 旧 decision 格式（无 tier 字段）兼容：KEEP→tier1 / DISCARD→tier3
3. _force_keep 白名单强制 tier1（geo_strategy 域），且不误伤非白名单实体
4. _fallback_classify 职能部门排除（国防部 DISCARD；公司/国家/国务院不误排）
5. _is_fallback_dept_name 后缀清单边界
6. 无 LLM 兜底路径端到端：Country tier1、部门 DISCARD
7. build_registry / _precheck 走公开 query() API（假图无 _conn，穿透即失败）
"""
import asyncio
import json
import os
import sys
from types import SimpleNamespace

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

os.environ.setdefault("FORGE_PROVIDER", "lmstudio")
os.environ.setdefault("FORGE_EMBED_PROVIDER", "lmstudio")
os.environ["FORGE_LLM_REVIEW"] = "1"  # 确保走 LLM 分类路径（config 在 import 时读取）
_REPO_RULE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "rule")
os.environ["FORGE_RULE_DIR"] = os.path.abspath(_REPO_RULE_DIR)

from strategy_forge.core.llm_client import DeductionLLMClient
from strategy_forge.engine.entity_registry import (EntityRegistry, RegisteredEntity,
                                                   _fallback_classify,
                                                   _is_fallback_dept_name,
                                                   build_registry)


# ── 测试基础设施 ────────────────────────────────────────────────────────────

class _FakeGraph:
    """只实现公开 query() API 的假图——没有 _conn 属性。

    生产代码若穿透 graph._conn 私有属性会立刻 AttributeError。
    """
    NODE_TABLE = "Entity"

    def __init__(self, rows):
        self._rows = rows
        self.queries = []

    def query(self, cypher, params=None):
        self.queries.append(cypher)
        return self._rows


def _mock_llm(monkeypatch, l1_output, l2_output, l3_output=None):
    """把 DeductionLLMClient.chat_json 替换为按 schema_name 分发固定输出的 mock。"""
    l3_default = {"downgrades": [], "merges": [], "notes": ""}
    l3_payload = json.dumps(l3_output or l3_default, ensure_ascii=False)

    async def fake_chat_json(self, messages, system="", schema_name="l1_entities",
                             max_tokens=0, temperature=0, **kw):
        if schema_name == "l1_entities":
            content = json.dumps(l1_output, ensure_ascii=False)
        elif schema_name == "l2_results":
            content = json.dumps(l2_output, ensure_ascii=False)
        else:
            content = l3_payload
        return SimpleNamespace(content=content)

    monkeypatch.setattr(DeductionLLMClient, "chat_json", fake_chat_json)


def _l1(entities):
    """构造 Layer1 归一化输出（实体原样保留）。"""
    return {"entities": [
        {"name": n, "aliases": [], "type": t, "description": d}
        for (n, t, d) in entities
    ]}


def _l2(results):
    """构造 Layer2 判定输出。results: [(name, tier, reason, group), ...]"""
    return {"results": [
        {"name": n, "tier": t, "reason": r, "group": g}
        for (n, t, r, g) in results
    ]}


# ── 1. LLM 路径：tier3 职能部门永不成为智能体 ─────────────────────────────

def test_pipeline_tier3_dept_never_becomes_agent(monkeypatch):
    rows = [
        ["k1", "蓝国", "国家", "海洋国家"],
        ["k2", "红国", "国家", "大陆国家"],
        ["k3", "蓝国国防部", "组织", "蓝国军事职能部门"],
        ["k4", "蓝国总统", "人物", "蓝国领导人"],
    ]
    _mock_llm(
        monkeypatch,
        _l1([("蓝国", "国家", "海洋国家"), ("红国", "国家", "大陆国家"),
             ("蓝国国防部", "组织", "蓝国军事职能部门"), ("蓝国总统", "人物", "蓝国领导人")]),
        _l2([
            ("蓝国", 1, "主权国家，独立决策", ""),
            ("红国", 1, "主权国家，独立决策", ""),
            ("蓝国国防部", 3, "职能部门，决策空间被蓝国覆盖", "蓝国"),
            ("蓝国总统", 2, "国家领导人，归属蓝国", "蓝国"),
        ]),
    )
    reg = asyncio.run(build_registry(_FakeGraph(rows), source_material="蓝国与红国的对抗推演素材A"))

    tier1_names = {e.name for e in reg.get_tier1()}
    assert tier1_names == {"蓝国", "红国"}, f"tier1 智能体集合错误: {tier1_names}"
    # 核心回归：职能部门不得出现在智能体列表
    assert "蓝国国防部" not in tier1_names
    dept = reg.entities["蓝国国防部"]
    assert dept.decision == "DISCARD" and dept.tier == 3
    # 总统（头衔/人物）tier2：保留但不生成智能体
    assert "蓝国总统" not in tier1_names
    assert "蓝国总统" in {e.name for e in reg.get_tier2()}
    assert reg.tier1_count == 2 and reg.tier2_count == 1 and reg.discarded == 1


def test_pipeline_legacy_decision_format_compat(monkeypatch):
    """L2 旧格式（无 tier 字段，仅 decision）兼容：KEEP→tier1 / DISCARD→tier3。"""
    rows = [
        ["k5", "绿国", "国家", ""],
        ["k6", "橙国", "国家", ""],
    ]
    _mock_llm(
        monkeypatch,
        _l1([("绿国", "国家", ""), ("橙国", "国家", "")]),
        {"results": [
            {"name": "绿国", "decision": "KEEP", "reason": "主权国家"},
            {"name": "橙国", "decision": "DISCARD", "reason": "背景国家"},
        ]},
    )
    reg = asyncio.run(build_registry(_FakeGraph(rows), source_material="绿国与橙国的对抗推演素材B"))
    assert reg.entities["绿国"].tier == 1 and reg.entities["绿国"].decision == "KEEP"
    assert reg.entities["橙国"].tier == 3 and reg.entities["橙国"].decision == "DISCARD"
    assert {e.name for e in reg.get_tier1()} == {"绿国"}


def test_pipeline_whitelist_force_keep(monkeypatch):
    """_force_keep 白名单强制 tier1（即使 L2 误判 tier3），且不误伤非白名单实体。"""
    import strategy_forge.engine.entity_registry as er_mod
    # 解耦数据文件：注入固定白名单 + 域同义词段（结构与 entity_alias.json 一致）
    monkeypatch.setattr(er_mod, "_alias_data", {
        "_force_keep": {"all": [], "geo_strategy": ["美国", "中国"], "history": [], "novel": []},
        "geo_strategy": {"美国": ["美方"], "中国": ["中方"]},
    })
    rows = [
        ["k7", "美国", "国家", ""],
        ["k8", "中国", "国家", ""],
        ["k9", "国防部", "组织", ""],
    ]
    _mock_llm(
        monkeypatch,
        _l1([("美国", "国家", ""), ("中国", "国家", ""), ("国防部", "组织", "")]),
        # 模拟"坏 LLM"：把白名单国家全部误判为 tier3
        _l2([("美国", 3, "误判", ""), ("中国", 3, "误判", ""), ("国防部", 3, "职能部门", "")]),
    )
    reg = asyncio.run(build_registry(_FakeGraph(rows), source_material="对抗素材C",
                                     domain="geo_strategy"))
    tier1_names = {e.name for e in reg.get_tier1()}
    assert tier1_names == {"美国", "中国"}, f"白名单未强制 tier1: {tier1_names}"
    assert "国防部" not in tier1_names, "白名单误伤非白名单实体"
    assert reg.entities["国防部"].decision == "DISCARD"


# ── 2. 兜底路径：职能部门排除 ───────────────────────────────────────────────

def test_is_fallback_dept_name():
    # 明确行政后缀 → 排除
    for n in ("国防部", "外交部", "发改委", "情报局", "办公厅", "安全委员会",
              "情报司", "海关总署", "事务部"):
        assert _is_fallback_dept_name(n), f"应判为职能部门: {n}"
    # 公司/国家/歧义词 → 不排除
    for n in ("公司", "跨国公司", "委内瑞拉", "美国", "国务院", "法院",
              "白宫", "五角大楼", "央行", "华为", "蓝国", "政府", "美国政府"):
        assert not _is_fallback_dept_name(n), f"不应判为职能部门: {n}"
    assert not _is_fallback_dept_name("")


def test_fallback_classify_excludes_depts():
    ents = [
        RegisteredEntity(name="蓝国", type="国家", freq=10),
        RegisteredEntity(name="蓝国国防部", type="组织", freq=8),
        RegisteredEntity(name="华为公司", type="组织", freq=8),
        RegisteredEntity(name="情报司", type="组织", freq=5),
        RegisteredEntity(name="总统", type="人物", freq=6),
        RegisteredEntity(name="委内瑞拉", type="国家", freq=1),
        RegisteredEntity(name="国务院", type="组织", freq=10),
    ]
    reg = EntityRegistry()
    reg.total = len(ents)
    _fallback_classify(reg, ents)
    by_name = {e.name: e for e in ents}
    # 国家 → tier1
    assert by_name["蓝国"].tier == 1 and by_name["蓝国"].decision == "KEEP"
    assert by_name["委内瑞拉"].tier == 1, "国家名不受部门后缀规则影响"
    # 职能部门 → DISCARD（核心回归：兜底路径也不得成为智能体）
    assert by_name["蓝国国防部"].decision == "DISCARD"
    assert "职能部门" in by_name["蓝国国防部"].reason
    assert by_name["情报司"].decision == "DISCARD"
    # 公司不是职能部门 → 不排除
    assert by_name["华为公司"].tier == 1
    # 纯头衔人物 → 至多 tier2（不生成智能体）
    assert by_name["总统"].tier == 2
    # 国务院（院）语义有歧义，保守不排除
    assert by_name["国务院"].tier == 1
    # tier1 列表（= 智能体来源）不含任何部门
    tier1_names = {e.name for e in reg.get_tier1()}
    assert "蓝国国防部" not in tier1_names and "情报司" not in tier1_names


def test_fallback_no_llm_end_to_end():
    """无 LLM 路径（source_material 为空）端到端：Country tier1、部门 DISCARD。"""
    rows = [
        ["k10", "蓝国", "国家", "海洋国家"],
        ["k11", "国防部", "组织", "军事职能部门"],
        ["k12", "红国", "国家", "大陆国家"],
    ]
    pre = SimpleNamespace(result=SimpleNamespace(
        entity_frequencies={"蓝国": 10, "国防部": 8, "红国": 9},
        entity_aliases={},
    ))
    graph = _FakeGraph(rows)
    reg = asyncio.run(build_registry(graph, preprocessor=pre, source_material=""))
    tier1_names = {e.name for e in reg.get_tier1()}
    assert tier1_names == {"蓝国", "红国"}, f"无 LLM 兜底 tier1 错误: {tier1_names}"
    assert reg.entities["国防部"].decision == "DISCARD"
    # 全程走公开 query() API，未穿透 _conn（_FakeGraph 无该属性）
    assert graph.queries, "build_registry 未调用 graph.query()"


# ── 3. 描述富化（P3 关联回归：子串误配防护） ───────────────────────────────

def test_enrich_skips_2char_substring_mismatch():
    """2 字碎片名不得子串误配到复合名实体（旧版会把无关描述拼上去）。"""
    rows = [
        ["f1", "白宫", "组织", "美国总统办公地"],
        ["f2", "北白宫南", "组织", ""],
    ]
    reg = asyncio.run(build_registry(_FakeGraph(rows), source_material=""))
    # "北白宫南" 无描述：2 字 "白宫" 不满足 >=3 字兜底门槛 → 保持为空
    assert reg.entities["北白宫南"].rich_description == ""
    # 自身碎片有描述的实体不受影响
    assert reg.entities["白宫"].rich_description == "美国总统办公地"


def test_enrich_fuzzy_still_works_for_3char():
    """>=3 字的合法子串兜底仍然生效（防止修复过度）。"""
    rows = [
        ["f3", "理事会", "组织", "决策机构"],
        ["f4", "全球理事会决议", "事件", ""],
    ]
    reg = asyncio.run(build_registry(_FakeGraph(rows), source_material=""))
    assert reg.entities["全球理事会决议"].rich_description == "决策机构"


# ── 4. precheck 公开 API ────────────────────────────────────────────────────

def test_precheck_uses_public_query_api():
    from strategy_forge.engine.orchestrator import _precheck_entity_quality
    graph = _FakeGraph([["某部", "组织", "d"], ["蓝国", "国家", ""]])
    logs = []
    # _FakeGraph 无 _conn：若穿透私有属性 → AttributeError 被 except 吞掉 → queries 为空
    _precheck_entity_quality(graph, None, lambda p, m: logs.append(m))
    assert graph.queries, "_precheck_entity_quality 未走公开 query() API"
