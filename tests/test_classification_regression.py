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
from strategy_forge.engine.entity_registry import (
    EntityRegistry,
    RegisteredEntity,
    _fallback_classify,
    _is_fallback_dept_name,
    build_registry,
)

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


# ── 5. layer3 配置回退 + 去重地理守卫（2026-12 深度审查批次⑦） ─────────────

def test_layer3_config_narrative_falls_back_to_novel():
    """narrative/history（yaml 无此键）须回退 novel 配置，而非旧版的空 dict。

    旧版 data.get(domain, {}) 对缺失域返回 {}，{} 是 dict → isinstance 恒真
    直接返回空配置，回退分支成死代码。修复后 narrative → novel（含 system_prompt）。
    """
    from strategy_forge.engine.entity_registry import _load_layer3_config
    cfg = _load_layer3_config("narrative")
    assert cfg, "narrative 域回退到空配置（死代码未修复）"
    assert (cfg.get("system_prompt") or "").strip(), "narrative 回退缺 novel system_prompt"
    # 未知域回退 geo_strategy（非空、含地缘提示词）
    unknown = _load_layer3_config("nonexistent_domain_xyz")
    assert unknown and (unknown.get("system_prompt") or "").strip()


def test_dedup_fallback_geo_deny_suffix_not_merged():
    """地理特征拒绝后缀：'朝鲜' 不得被吞进 '朝鲜半岛'（子串误配）。

    非地理后缀（'蓝国政府'）仍正常合并，防止修复过度。
    """
    from strategy_forge.engine.entity_registry import _dedup_fallback
    # 地理特征：半岛结尾 → 不合并，两者都保留
    out = _dedup_fallback(
        [{"name": "朝鲜", "type": "国家", "description": "", "id": "1"},
         {"name": "朝鲜半岛", "type": "地点", "description": "", "id": "2"}],
        {})
    names = {d["name"] for d in out}
    assert "朝鲜" in names and "朝鲜半岛" in names, f"地理误配未拦截: {names}"
    # 对照：非地理后缀仍合并（短名被长名吸收）
    out2 = _dedup_fallback(
        [{"name": "蓝国", "type": "国家", "description": "", "id": "1"},
         {"name": "蓝国政府", "type": "组织", "description": "", "id": "2"}],
        {})
    names2 = {d["name"] for d in out2}
    assert "蓝国政府" in names2 and "蓝国" not in names2, f"正常合并被破坏: {names2}"


# ── 6. Kuzu ID 保留/回贴（2026-12 深度审查：批次⑦跨批合并引入的 ID 丢失回归） ──

def test_memory_merge_preserves_kuzu_id():
    """_memory_merge 必须保留 Kuzu ID（P2 回归）。

    旧版合并输出丢弃 id → 经全局精修（LLM 输出无 id）后只能靠名称回填，
    改名实体必丢 ID → 关系反哺跳过（真实 E2E 中 4 个 tier1 智能体受影响）。
    """
    from strategy_forge.engine.entity_registry import _memory_merge
    pool = [
        {"name": "史密斯", "aliases": ["史先生"], "type": "人物", "description": "d1", "id": "k1"},
        {"name": "史密斯", "aliases": [], "type": "人物", "description": "d2", "id": "k1"},
        {"name": "蓝国", "aliases": [], "type": "国家", "description": "d3", "id": "k2"},
        {"name": "无ID实体", "aliases": [], "type": "组织", "description": "d4", "id": ""},
    ]
    merged, _ = _memory_merge(pool, "geo_strategy")
    by_name = {m["name"]: m for m in merged}
    assert by_name["史密斯"]["id"] == "k1", "同名合并丢失 Kuzu ID"
    assert by_name["蓝国"]["id"] == "k2", "独立实体 ID 丢失"
    assert by_name["无ID实体"]["id"] == "", "无 ID 实体应保持空（不得捏造）"


def test_memory_merge_alias_absorption_carries_id():
    """别名实体被主名吸收时，其 Kuzu ID 一并迁移（不随 merge_sources 丢弃）。"""
    from strategy_forge.engine.entity_registry import _memory_merge
    pool = [
        {"name": "史密斯", "aliases": ["史先生"], "type": "人物", "description": "d1", "id": "k1"},
        {"name": "史先生", "aliases": [], "type": "人物", "description": "d2", "id": "k9"},
    ]
    merged, _ = _memory_merge(pool, "geo_strategy")
    by_name = {m["name"]: m for m in merged}
    assert "史先生" not in by_name, "别名条目应被主名吸收"
    # 主名保留自身 ID（首个非空）；被吸收条目的 ID 不致主名 ID 为空
    assert by_name["史密斯"]["id"] == "k1"


def test_global_refine_reattaches_kuzu_id(monkeypatch):
    """精修后按名称/别名回贴 Kuzu ID（P2 回归）。

    LLM 精修输出无 id 字段：改名实体（旧名留在 aliases）须从预合并输入找回
    ID；新造实体（输入中不存在）保持无 ID（无图谱节点，关系反哺正确跳过）。
    """
    from types import SimpleNamespace

    from strategy_forge.core.llm_client import DeductionLLMClient
    from strategy_forge.engine import entity_registry as er_mod

    async def fake_chat_json(self, messages, system="", schema_name="", **kw):
        # 精修 LLM 把 "史密斯" 改名为 "史密斯教授"（旧名保留在 aliases）+ 新造一个
        return SimpleNamespace(content=json.dumps({"entities": [
            {"name": "史密斯教授", "aliases": ["史密斯"], "type": "人物", "description": "d"},
            {"name": "新造实体", "aliases": [], "type": "组织", "description": "d"},
        ]}, ensure_ascii=False))

    monkeypatch.setattr(DeductionLLMClient, "chat_json", fake_chat_json)
    merged = [
        {"name": "史密斯", "aliases": [], "type": "人物", "description": "d", "id": "k1"},
    ]
    out = asyncio.run(er_mod._layer1_global_refine(merged, [], "原文", None))
    by_name = {e["name"]: e for e in out}
    assert by_name["史密斯教授"].get("id") == "k1", "改名实体未经别名找回 ID"
    assert not by_name["新造实体"].get("id"), "新造实体不应有 ID（无图谱节点）"


# ── 7. 第二轮实体规则批次回归（2026-12：P1-1 环/链、P2-1 完整性、P2-2 _default、P2-3 投票、P3-1 温度） ──

def test_memory_merge_alias_cycle_no_entity_loss():
    """P1-1：别名互引环不得双实体丢失。

    旧版单遍迁移：分片A 注册"闯王"带别名"李自成"、分片B 注册"李自成"带
    别名"闯王"→ 两个名字都进 merge_sources，全部实体信息凭空消失。
    现并查集等价类：环安全，合并为单实体且信息完整。
    """
    from strategy_forge.engine.entity_registry import _memory_merge
    pool = [
        {"name": "闯王", "aliases": ["李自成"], "type": "人物", "description": "d1", "id": "k1"},
        {"name": "李自成", "aliases": ["闯王"], "type": "人物", "description": "d2", "id": "k2"},
    ]
    merged, _ = _memory_merge(pool, "geo_strategy")
    assert len(merged) == 1, f"互引环应合并为单实体，实际 {len(merged)} 个: {merged}"
    m = merged[0]
    names = {m["name"], *m["aliases"]}
    assert names == {"闯王", "李自成"}, f"环上两名字应都在输出中: {names}"
    assert "d1" in m["description"] and "d2" in m["description"], "环上信息不得丢失"
    assert m["id"], "ID 不得随环归并丢弃"


def test_memory_merge_chain_order_independent():
    """P1-1：别名链（A带别名B、B带别名C）归并与迭代顺序无关，信息完整。"""
    from strategy_forge.engine.entity_registry import _memory_merge
    pool = [
        {"name": "甲组织", "aliases": ["乙组织"], "type": "组织", "description": "da", "id": "k1"},
        {"name": "乙组织", "aliases": ["丙组织"], "type": "组织", "description": "db", "id": "k2"},
        {"name": "丙组织", "aliases": [], "type": "组织", "description": "dc", "id": "k3"},
    ]
    merged, _ = _memory_merge(pool, "geo_strategy")
    assert len(merged) == 1, f"链式别名应归并为单实体，实际 {len(merged)} 个: {merged}"
    m = merged[0]
    for d in ("da", "db", "dc"):
        assert d in m["description"], f"链上信息 {d} 丢失"
    assert m["id"] in ("k1", "k2", "k3"), "链归并后 ID 应保留链上任一非空 ID"


def test_memory_merge_type_vote_tie_deterministic():
    """P2-3：类型投票平票时结果确定（sorted 后 max，不依赖 PYTHONHASHSEED）。"""
    from strategy_forge.engine.entity_registry import _memory_merge
    pool = [
        {"name": "实体X", "aliases": [], "type": "组织", "description": "d", "id": ""},
        {"name": "实体X", "aliases": [], "type": "人物", "description": "d", "id": ""},
    ]
    merged, _ = _memory_merge(pool, "geo_strategy")
    # 平票（各1票）：确定性规则应选字典序较小者"人物"（sorted 后首个最大值）
    assert merged[0]["type"] == "人物", f"平票结果不确定: {merged[0]['type']}"


def test_global_refine_restores_missing_entities(monkeypatch):
    """P2-1：LLM 精修输出截断/漏实体时按名称/ID 核对原样补回。"""
    from strategy_forge.core.llm_client import DeductionLLMClient
    from strategy_forge.engine import entity_registry as er_mod

    async def fake_chat_json(self, messages, system="", schema_name="", **kw):
        # 模拟 max_tokens 截断：2 个输入实体只返回 1 个，且无别名交叉引用
        return SimpleNamespace(content=json.dumps({"entities": [
            {"name": "史密斯", "aliases": [], "type": "人物", "description": "d"},
        ]}, ensure_ascii=False))

    monkeypatch.setattr(DeductionLLMClient, "chat_json", fake_chat_json)
    merged = [
        {"name": "史密斯", "aliases": [], "type": "人物", "description": "d", "id": "k1"},
        {"name": "蓝国", "aliases": [], "type": "国家", "description": "d", "id": "k2"},
    ]
    out = asyncio.run(er_mod._layer1_global_refine(merged, [], "原文", None))
    by_name = {e["name"]: e for e in out}
    assert "史密斯" in by_name and "蓝国" in by_name, f"缺失实体未补回: {list(by_name)}"
    assert by_name["蓝国"].get("id") == "k2", "补回实体应保留原 Kuzu ID"


def test_domain_prompt_default_fallback_alive():
    """P2-2：_default 兜底链必须存活（旧版 startswith('_') 把它滤掉→恒死）。"""
    from strategy_forge.core.rule_templates import get_domain_prompt
    val = get_domain_prompt("不存在的域_xyz", "l2_entity_rules")
    assert val, "_default 兜底链死亡：未匹配域拿到空 prompt"
    assert "通用博弈分析专家" in val, f"兜底内容异常: {val[:50]}"


def test_detect_domain_temperature_zero():
    """P3-1：领域识别必须 temperature=0（确定性分类，跨次可复现）。"""
    from strategy_forge.engine.rule_engine import RuleEngine
    captured = {}

    class FakeClient:
        async def chat_json(self, messages, **kw):
            captured.update(kw)
            return SimpleNamespace(content='{"domain": "military", "confidence": 0.9}')

    dom = asyncio.run(RuleEngine.detect_domain("两国边境爆发激烈交火", FakeClient()))
    assert captured.get("temperature") == 0, f"detect_domain 温度非 0: {captured.get('temperature')}"
    assert dom == "military"
