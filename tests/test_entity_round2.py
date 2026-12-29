"""第二轮审计回归测试：实体治理 / 规则引擎 / 图谱数据完整性（全离线，无 LLM）。

覆盖（编号对应审计清单）：
- P1-1a  Layer2 LLM 大面积故障哨兵（_is_llm_failure_discard / _layer2_classify_all）
- P1-1b  agent_factory 零智能体守卫（persons 非空但 agents 为空 → raise）
- P1-2   Layer3 缓存命中路径仍执行别名词典预合并
- P1-3   graph_builder 别名归一接线 / prompt 矛盾消除 / _UNKNOWN 恒注入
- P1-3c  graph_store.upsert_relation 端点缺失 → False + warning
- P2-4   add_event 反斜杠+单引号转义往返
- P2-5   upsert_entity 空值不覆盖已有属性
- P2-6   merge_alias_nodes 出/入边重指携带 evidence + 自环跳过
- P2-7   preprocessor dim<=0 路径携带 entity_aliases
- P2-8   实体频次统计排除 std_name ⊂ alias 双计
- P2-9   私密事件可见性按 "|" 拆分精确匹配（非子串）
- P2-10  add_event_memory 嵌入失败计数 + warning
- P2-11  条件正则支持负号 + 解析失败告警
- P2-12  幽灵指标运行期 fail-closed（缓存/原子/非缓存三路径）
- P2-13  Layer3 缓存键含 domain + source 哈希
- P2-14  _pre_merge_aliases 歧义告警 + 源别名转移
- P2-15  _apply_layer3_result 与新鲜路径对齐（别名转移 + discard_reasons）
- P2-16  方差日志有界 deque(maxlen=200)
- P2-17  extract_keywords 排序确定性（(-len, 词面) 全序）
- P2-18  _entity_role 域角色优先于企业类型回退
- P2-19  ontology 强制类型"缺则补"（不再受 <10 限制）
- P2-20  seed_extractor 0-1 比例值 ×100 重标
"""
import asyncio
import contextlib
import logging
import os
import sys
from collections import deque
from types import SimpleNamespace

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

os.environ.setdefault("FORGE_PROVIDER", "lmstudio")
os.environ.setdefault("FORGE_EMBED_PROVIDER", "lmstudio")


def _noop_log(phase, msg):
    pass


# ══════════════════════════════════════════════════════════════════
# P1-1a: Layer2 LLM 大面积故障哨兵
# ══════════════════════════════════════════════════════════════════

def test_llm_failure_marker_recognition():
    from strategy_forge.engine.entity_registry import _is_llm_failure_discard
    # 故障类弃用
    assert _is_llm_failure_discard({"decision": "DISCARD", "reason": "批次1重试失败"})
    assert _is_llm_failure_discard({"decision": "DISCARD", "reason": "批次2LLM失败"})
    assert _is_llm_failure_discard({"decision": "DISCARD", "reason": "LLM未覆盖"})
    # 语义弃用 / KEEP / 空 → 非故障
    assert not _is_llm_failure_discard({"decision": "DISCARD", "reason": "职能部门，无决策权"})
    assert not _is_llm_failure_discard({"decision": "KEEP", "reason": "LLM未覆盖"})
    assert not _is_llm_failure_discard(None)
    assert not _is_llm_failure_discard({})


def test_layer2_mass_failure_raises_sentinel(monkeypatch):
    """全部批次+重试均失败 → 故障占比 100% → RuntimeError（build_registry 兜底）。"""
    import strategy_forge.engine.entity_registry as er

    async def _always_fail(batch, source, idx, total, log_fn, domain_rules):
        raise ConnectionError("LLM connection refused")

    monkeypatch.setattr(er, "_layer2_classify_batch", _always_fail)
    entities = [{"name": f"E{i}", "type": "Country"} for i in range(4)]
    with pytest.raises(RuntimeError, match="大面积故障"):
        asyncio.run(er._layer2_classify_all(entities, "材料", batch_size=10))


def test_layer2_partial_failure_below_threshold_ok(monkeypatch):
    """故障占 50% 但 KEEP 未少于一半 → 不抛（交由后续流程处理）。"""
    import strategy_forge.engine.entity_registry as er

    async def _mixed(batch, source, idx, total, log_fn, domain_rules):
        if any(e["name"] == "A国" for e in batch):
            raise ConnectionError("down")
        return [{"name": e["name"], "decision": "KEEP", "tier": 1,
                 "reason": "核心博弈者", "group": ""} for e in batch]

    monkeypatch.setattr(er, "_layer2_classify_batch", _mixed)
    entities = [{"name": "A国", "type": "Country"}, {"name": "B国", "type": "Country"}]
    decisions = asyncio.run(er._layer2_classify_all(entities, "材料", batch_size=1))
    assert decisions["A国"]["decision"] == "DISCARD"
    assert "重试失败" in decisions["A国"]["reason"]
    assert decisions["B国"]["decision"] == "KEEP"


def test_layer2_semantic_discard_majority_no_raise(monkeypatch):
    """语义 tier3 弃用（非故障）占多数 → 不抛哨兵。"""
    import strategy_forge.engine.entity_registry as er

    async def _semantic_discard(batch, source, idx, total, log_fn, domain_rules):
        return [{"name": e["name"], "decision": "DISCARD", "tier": 3,
                 "reason": "职能部门，无独立决策权", "group": ""} for e in batch]

    monkeypatch.setattr(er, "_layer2_classify_batch", _semantic_discard)
    entities = [{"name": f"D{i}", "type": "Organization"} for i in range(4)]
    decisions = asyncio.run(er._layer2_classify_all(entities, "材料", batch_size=10))
    assert all(d["decision"] == "DISCARD" for d in decisions.values())


# ══════════════════════════════════════════════════════════════════
# P1-1b: agent_factory 零智能体守卫 + P2-18 域角色优先
# ══════════════════════════════════════════════════════════════════

class _GraphStub:
    def upsert_agent_node(self, *args, **kwargs):
        pass

    def upsert_relation(self, *args, **kwargs):
        return True


def _fake_chat_ok(messages, system, temperature):
    return '{"persona": "测试人格", "background": "背景", "goals": ["目标1"]}'


def test_agent_factory_zero_agents_raises(monkeypatch):
    """persons 非空但 persona 构建全部异常 → 显式 RuntimeError，不静默零智能体。"""
    import strategy_forge.engine.agent_factory as af

    # 在 fallback 模板注入不存在的占位符 → Template.substitute 抛 KeyError，
    # 且该异常发生在 gen_one 的 try 之外 → results 全为 Exception → agents 为空。
    monkeypatch.setattr(af, "_PERSONA_PROMPT_FALLBACK",
                        af._PERSONA_PROMPT_FALLBACK + "$broken_placeholder_zz")
    with pytest.raises(RuntimeError, match="persona 生成失败"):
        asyncio.run(af.create_agents_from_graph(
            graph=_GraphStub(), source_material="测试材料", log_fn=_noop_log,
            intel_list=[{"name": "A国", "type": "国家", "id": "a", "freq": 3}],
            domain="geo_strategy", entity_registry=None, chat_fn=_fake_chat_ok))


def test_entity_role_prefers_domain_role_over_company_type():
    """P2-18: geo_strategy 域的 Organization 实体应拿域角色，而非"科技企业"。"""
    import strategy_forge.engine.agent_factory as af

    captured: list[str] = []

    def _chat(messages, system, temperature):
        captured.append(messages[0].content)
        return _fake_chat_ok(messages, system, temperature)

    agents = asyncio.run(af.create_agents_from_graph(
        graph=_GraphStub(), source_material="材料", log_fn=_noop_log,
        intel_list=[{"name": "北约", "type": "Organization", "id": "n1", "freq": 5}],
        domain="geo_strategy", entity_registry=None, chat_fn=_chat))
    assert len(agents) == 1
    assert captured, "persona prompt 应被生成"
    assert "地缘战略决策主体" in captured[0]
    assert "科技企业或行业参与者" not in captured[0]


def test_entity_role_business_domain_gets_business_role():
    """business 域企业实体 → 域角色（企业或行业参与者…），对照 geo 用例。"""
    import strategy_forge.engine.agent_factory as af

    captured: list[str] = []

    def _chat(messages, system, temperature):
        captured.append(messages[0].content)
        return _fake_chat_ok(messages, system, temperature)

    asyncio.run(af.create_agents_from_graph(
        graph=_GraphStub(), source_material="材料", log_fn=_noop_log,
        intel_list=[{"name": "X公司", "type": "公司", "id": "c1", "freq": 5}],
        domain="business", entity_registry=None, chat_fn=_chat))
    assert captured
    assert "市场份额" in captured[0]  # business 域 agent_domain_role 特征词


# ══════════════════════════════════════════════════════════════════
# P1-2 + P2-13 + P2-14 + P2-15 + P2-16: entity_registry Layer3
# ══════════════════════════════════════════════════════════════════

def _mk_registry(names: list[tuple[str, str, int]], aliases: dict | None = None):
    from strategy_forge.engine.entity_registry import EntityRegistry, RegisteredEntity
    reg = EntityRegistry()
    for nm, tp, freq in names:
        reg.entities[nm] = RegisteredEntity(
            name=nm, type=tp, freq=freq, decision="KEEP", tier=1,
            aliases=list((aliases or {}).get(nm, [])))
    reg.total = len(reg.entities)
    reg.kept = len(reg.entities)
    return reg


def test_layer3_cache_key_includes_domain_and_source():
    """P2-13: 同构 KEEP 集合在不同 domain/source 下不得串用缓存键。"""
    from strategy_forge.engine.entity_registry import _layer3_cache_key
    reg = _mk_registry([("美国", "Country", 5), ("中国", "Country", 4)])
    k1 = _layer3_cache_key(reg, domain="geo_strategy", source="材料A")
    k2 = _layer3_cache_key(reg, domain="business", source="材料A")
    k3 = _layer3_cache_key(reg, domain="geo_strategy", source="材料B")
    k4 = _layer3_cache_key(reg, domain="geo_strategy", source="材料A")
    assert k1 != k2, "domain 不同 → 键不同"
    assert k1 != k3, "source 不同 → 键不同"
    assert k1 == k4, "相同输入 → 键确定一致"


def test_cache_hit_still_pre_merges_aliases(monkeypatch):
    """P1-2: 缓存命中路径必须先执行别名词典预合并（旧版跳过 → 别名残留 KEEP）。"""
    import strategy_forge.engine.entity_registry as er

    reg = _mk_registry([("美国", "Country", 5), ("华府", "Country", 2),
                        ("北约", "Organization", 3), ("欧盟", "Organization", 3)])
    monkeypatch.setattr(er, "_load_alias_dict", lambda domain: {"美国": {"华府"}})

    # 以"变更前"registry 状态播种缓存（与 ck_pre 计算口径一致）
    ck = er._layer3_cache_key(reg, domain="geo_strategy", source="P1-2-测试材料")
    er._layer3_decision_cache.set(ck, {"downgrades": [], "merges": [], "notes": ""})

    asyncio.run(er._layer3_cross_validate(reg, "P1-2-测试材料", domain="geo_strategy"))

    # 预合并已执行：华府并入美国（即使 L3 缓存命中）
    assert reg.entities["华府"].decision == "DISCARD"
    assert "代码别名合并" in reg.discard_reasons
    assert reg.entities["美国"].freq == 7
    assert reg.kept == 3


def test_pre_merge_ambiguity_warns_and_transfers_aliases(caplog):
    """P2-14: 别名歧义认领 → 告警；合并时转移源实体已积累的别名。"""
    import strategy_forge.engine.entity_registry as er

    reg = _mk_registry([("主A", "Country", 1), ("主B", "Country", 1),
                        ("X", "Country", 2)],
                       aliases={"X": ["X旧"]})
    alias_dict = {"主A": {"X"}, "主B": {"X"}}  # X 被两个主名认领
    with caplog.at_level(logging.WARNING, logger="strategy_forge.engine.entity_registry"):
        n = er._pre_merge_aliases(reg, alias_dict)
    assert n == 1
    assert reg.entities["X"].decision == "DISCARD"
    # 字典序（插入序）后者认领：X → 主B
    assert reg.entities["主B"].freq == 3
    assert "X" in reg.entities["主B"].aliases
    assert "X旧" in reg.entities["主B"].aliases, "源实体别名应转移（P2-14③）"
    assert reg.discard_reasons.get("代码别名合并") == 1
    assert any("同时被主名" in r.getMessage() for r in caplog.records)


def test_apply_layer3_result_parity_with_fresh_path():
    """P2-15: 缓存应用路径与新鲜路径对齐——别名转移 + discard_reasons 计数。"""
    from strategy_forge.engine.entity_registry import _apply_layer3_result

    reg = _mk_registry([("A", "Country", 5), ("B", "Country", 3), ("C", "Country", 2)],
                       aliases={"A": ["甲"], "B": ["乙"]})
    _apply_layer3_result(reg, {
        "merges": [{"keep": "A", "discard": ["B"], "reason": "同一决策"}],
        "downgrades": [{"name": "C", "reason": "缓存冗余"}],
    })
    assert reg.entities["B"].decision == "DISCARD"
    assert "B" in reg.entities["A"].aliases
    assert "乙" in reg.entities["A"].aliases, "合并应转移源别名（P2-15①）"
    assert reg.entities["A"].freq == 8
    assert reg.discard_reasons.get("L3合并(同一决策)") == 1, "P2-15②"
    assert reg.entities["C"].decision == "DISCARD"
    assert reg.discard_reasons.get("L3(缓存冗余)") == 1, "P2-15②"


def test_variance_log_is_bounded_deque():
    """P2-16: 方差日志为有界 deque(maxlen=200)，长会话不再无界增长。"""
    import strategy_forge.engine.entity_registry as er
    assert isinstance(er._layer3_variance_log, deque)
    assert er._layer3_variance_log.maxlen == 200
    saved = list(er._layer3_variance_log)
    try:
        er._layer3_variance_log.clear()
        for i in range(250):
            er._layer3_variance_log.append({"i": i})
        assert len(er._layer3_variance_log) == 200
        assert er._layer3_variance_log[0]["i"] == 50   # 最旧 50 条被逐出
        assert er._layer3_variance_log[-1]["i"] == 249
        assert er._layer3_variance_log[-2]["i"] == 248  # [-2] 索引兼容
    finally:
        er._layer3_variance_log.clear()
        er._layer3_variance_log.extend(saved)


def test_log_variance_merge_pairs_survive_nonempty_merges():
    """回归: merge_pairs 在 merges 非空时不得抛 TypeError。

    旧版 lambda 签名要 3 参却只解包 [:2] → 合并非空即崩、阶段3 整体失败
    （《大国博弈》auto 域实机运行死于此，0 智能体）。现解包完整 3 元组，
    且兼容 prompt schema (source/target) 与旧 schema (keep/discard)。
    """
    import strategy_forge.engine.entity_registry as er

    saved = list(er._layer3_variance_log)
    try:
        er._layer3_variance_log.clear()
        merges = [
            {"source": "华府", "target": "美国", "reason": "同一实体"},   # prompt schema
            {"keep": "UK", "discard": ["Britain"], "reason": "同一实体"},  # 旧 schema
            "not a dict",                                                    # 非 dict 忽略
        ]
        er._log_variance(10, [{"name": "X", "reason": "降级"}], merges, "note",
                         "geo_strategy")
        entry = er._layer3_variance_log[-1]
        assert entry["merge_count"] == 3
        assert entry["merge_pairs"] == ["美国←华府", "UK←Britain"]
        assert entry["downgrade_names"] == ["X"]
    finally:
        er._layer3_variance_log.clear()
        er._layer3_variance_log.extend(saved)


# ══════════════════════════════════════════════════════════════════
# P1-3: graph_builder 别名归一 / prompt 矛盾 / _UNKNOWN
# ══════════════════════════════════════════════════════════════════

def test_build_reverse_alias():
    from strategy_forge.engine.graph_builder import _build_reverse_alias
    rev = _build_reverse_alias({"美国": {"华府", "山姆大叔"}})
    assert rev["华府"] == "美国"
    assert rev["山姆大叔"] == "美国"
    assert rev["美国"] == "美国"


class _FakeExtractClient:
    def __init__(self, payload):
        self.payload = payload
        self.system = None
        self.users: list[str] = []

    async def chat_json(self, messages, system=None, **kwargs):
        self.system = system
        self.users.append(messages[0].content)
        return self.payload


class _FakeGraph:
    def __init__(self):
        self.entities: list[tuple] = []
        self.relations: list[tuple] = []

    def upsert_entity(self, eid, name, etype, desc=""):
        self.entities.append((eid, name, etype, desc))

    def upsert_relation(self, sid, tid, rel, weight=1.0, evidence=""):
        self.relations.append((sid, tid, rel, evidence))
        return True


def test_extract_normalizes_alias_endpoints():
    """P1-3: 抽取结果的实体名与关系端点经反向索引归一到标准名后再写库。"""
    from strategy_forge.engine.graph_builder import _extract_from_chunks, _make_id

    payload = ('{"entities": [{"entity": "华府", "type": "国家", "description": "d"}],'
               ' "relations": [{"source": "华府", "target": "山姆大叔",'
               ' "relation": "制裁", "evidence": "e"}]}')
    client = _FakeExtractClient(payload)
    graph = _FakeGraph()
    asyncio.run(_extract_from_chunks(
        client=client, chunks=["片段文本"], graph=graph, log_fn=_noop_log,
        entity_types=["国家"], relation_types=["制裁"],
        entity_aliases={"美国": {"华府", "山姆大叔"}}))

    assert len(graph.entities) == 1
    eid, name, _, _ = graph.entities[0]
    assert name == "美国"
    assert eid == _make_id("美国", "")
    # 关系两端均归一为同一标准名（不再分裂）
    assert graph.relations[0][0] == _make_id("美国", "")
    assert graph.relations[0][1] == _make_id("美国", "")
    # 白名单模式 system prompt 与候选清单一致（矛盾消除）
    assert client.system and "禁止新增候选清单之外的实体名" in client.system
    assert "美国" in client.users[0]


def test_extract_without_aliases_prompt_not_contradictory():
    """P1-3: 无别名词典时 prompt 明示"无限制"，system 不再声称白名单强制。"""
    from strategy_forge.engine.graph_builder import _extract_from_chunks

    payload = '{"entities": [], "relations": []}'
    client = _FakeExtractClient(payload)
    graph = _FakeGraph()
    asyncio.run(_extract_from_chunks(
        client=client, chunks=["片段文本"], graph=graph, log_fn=_noop_log,
        entity_types=["国家"], relation_types=["制裁"], entity_aliases=None))
    assert client.system and "禁止新增" not in client.system
    assert "(无限制)" in client.users[0]


def test_build_graph_injects_unknown_type_at_10_plus(monkeypatch):
    """P2-19(graph_builder 侧): 本体类型数 ≥10 时 _UNKNOWN 仍注入类型列表。"""
    import strategy_forge.core.llm_client as llm_mod
    import strategy_forge.engine.graph_builder as gb
    from strategy_forge.engine.models import EntityTypeDef, Ontology

    captured: dict = {}

    class _FakeLLMClient:
        def __init__(self):
            pass

        async def chat_json(self, messages, system=None, **kwargs):
            captured["system"] = system
            captured["user"] = messages[0].content
            return '{"entities": [], "relations": []}'

    monkeypatch.setattr(llm_mod, "DeductionLLMClient", _FakeLLMClient)
    onto = Ontology(
        entities=[EntityTypeDef(f"T{i}", f"描述{i}") for i in range(10)],
        relations=[])
    stub_pp = SimpleNamespace(result=SimpleNamespace(chunks=["测试文本片段。" * 30]))
    asyncio.run(gb.build_graph(
        source="测试材料", graph=_FakeGraph(), ontology=onto, log_fn=_noop_log,
        preprocessor=stub_pp))
    assert "_UNKNOWN" in captured["user"]


def test_build_graph_accepts_entity_aliases_param(monkeypatch):
    """P1-3: build_graph 新增可选 entity_aliases 参数并接线到抽取阶段。"""
    import strategy_forge.core.llm_client as llm_mod
    import strategy_forge.engine.graph_builder as gb
    from strategy_forge.engine.models import EntityTypeDef, Ontology

    captured: dict = {}

    class _FakeLLMClient:
        def __init__(self):
            pass

        async def chat_json(self, messages, system=None, **kwargs):
            captured["system"] = system
            captured["user"] = messages[0].content
            return '{"entities": [], "relations": []}'

    monkeypatch.setattr(llm_mod, "DeductionLLMClient", _FakeLLMClient)
    onto = Ontology(entities=[EntityTypeDef("国家", "主权国家")], relations=[])
    stub_pp = SimpleNamespace(result=SimpleNamespace(chunks=["测试文本片段。" * 30]))
    asyncio.run(gb.build_graph(
        source="测试材料", graph=_FakeGraph(), ontology=onto, log_fn=_noop_log,
        preprocessor=stub_pp, entity_aliases={"美国": ["华府"]}))
    assert captured["system"] and "禁止新增候选清单之外的实体名" in captured["system"]
    assert "华府" in captured["user"]  # 候选清单/别名映射注入


class _FakeSeqClient:
    """按调用次序返回预设 payload 序列（末项循环），用于驱动失败/解析失败分支。"""
    def __init__(self, payloads):
        self.payloads = list(payloads)
        self.calls = 0

    async def chat_json(self, messages, system=None, **kwargs):
        i = min(self.calls, len(self.payloads) - 1)
        self.calls += 1
        return self.payloads[i]


class _FakeBoomClient:
    """非连接异常 → _chunk_call 捕获返回 None → 计入 failed。"""
    async def chat_json(self, messages, system=None, **kwargs):
        raise ValueError("model overloaded")


def test_extract_stats_and_failure_classification():
    """抽取统计字典 + 失败分类：ok / parse_failed / failed / empty 各自归位。

    回归本次推演失败根因——主内容块解析失败曾被静默跳过、管线照常推进，
    最终报误导性「0 个智能体」。现 _extract_from_chunks 返回 stats 供阶段2
    产出预检，且 parse_failed 与合法 empty 块区分计数。
    """
    from strategy_forge.engine.graph_builder import _extract_from_chunks

    good = ('{"entities": [{"entity": "美国", "type": "国家", "description": "d"}],'
            ' "relations": []}')
    # 块0=正常, 块1=解析失败(截断), 块2=合法空块, 块3=调用失败
    client = _FakeSeqClient([good, "{truncated json", '{"entities": [], "relations": []}'])
    graph = _FakeGraph()
    stats = asyncio.run(_extract_from_chunks(
        client=client, chunks=["a", "b", "c"], graph=graph, log_fn=_noop_log,
        entity_types=["国家"], relation_types=[]))
    assert stats["chunks"] == 3
    assert stats["entities"] == 1          # 仅块0 贡献 1 实体
    assert stats["parse_failed"] == 1      # 块1 截断
    assert stats["empty"] == 1             # 块2 合法空
    assert stats["failed"] == 1            # parse_failed 计入 failed（调用失败 0 + 解析失败 1）
    assert len(graph.entities) == 1

    # 纯调用失败：boom client → failed 计数、零实体、不抛（由阶段2守卫裁决）
    stats2 = asyncio.run(_extract_from_chunks(
        client=_FakeBoomClient(), chunks=["a"], graph=_FakeGraph(), log_fn=_noop_log,
        entity_types=["国家"], relation_types=[]))
    assert stats2["failed"] == 1
    assert stats2["entities"] == 0


def test_parse_extraction_splits_dict_and_list():
    """_split_parsed 兼容 dict 与三元组数组两种结构（_parse_extraction 复用）。"""
    from strategy_forge.engine.graph_builder import _parse_extraction
    e, r = _parse_extraction('{"entities": [{"entity": "X"}], "relations": [{"source": "X", "target": "Y"}]}')
    assert len(e) == 1 and len(r) == 1
    e2, r2 = _parse_extraction('[{"entity": "X"}, {"source": "X", "target": "Y"}]')
    assert len(e2) == 1 and len(r2) == 1
    e3, r3 = _parse_extraction("not json at all")
    assert e3 == [] and r3 == []


def test_extract_accumulates_longest_description_across_chunks():
    """多块抽取同一实体：保留信息量最大的描述（不被后块短描述覆盖）。

    回归《大国博弈》中国实体根因——旧版逐块 upsert（后写覆盖）使先出现的丰富
    描述被后块一句静态短描述覆盖，导致 L2 分级误判、人设生成单薄。现 _extract
    _from_chunks 先按实体 ID 聚合最长描述再统一写库。
    """
    from strategy_forge.engine.graph_builder import _extract_from_chunks

    rich = "与俄罗斯举行联合海军巡航，坚定支持多边冲突解决机制"
    p0 = ('{"entities": ['
          '{"entity": "中国", "type": "国家", "description": "' + rich + '"},'
          '{"entity": "美国", "type": "国家", "description": "增加兵力部署"}'
          '], "relations": [{"source": "中国", "target": "美国",'
          ' "relation": "对抗", "evidence": "e0"}]}')
    p1 = ('{"entities": [{"entity": "中国", "type": "国家",'
          ' "description": "最大贸易对象"}], "relations": []}')
    client = _FakeSeqClient([p0, p1])
    graph = _FakeGraph()
    stats = asyncio.run(_extract_from_chunks(
        client=client, chunks=["a", "b"], graph=graph, log_fn=_noop_log,
        entity_types=["国家"], relation_types=["对抗"]))
    # 同一实体去重（中国跨 2 块 → 1 节点）；描述取块0 的更长版本
    by_name = {e[1]: e for e in graph.entities}
    assert len(graph.entities) == 2          # 中国 + 美国
    assert by_name["中国"][3] == rich        # 最长描述保留，未被"最大贸易对象"覆盖
    # 关系仍写入（实体先注册、关系后写，端点存在性满足）
    assert len(graph.relations) == 1
    # stats 按出现次数计（中国×2 + 美国×1 = 3），写库去重为 2 节点
    assert stats["entities"] == 3


# ══════════════════════════════════════════════════════════════════
# P1-3c / P2-4 / P2-5 / P2-6: graph_store（真实 Kuzu，临时目录）
# ══════════════════════════════════════════════════════════════════

@pytest.fixture()
def gstore(tmp_path):
    from strategy_forge.storage.graph_store import DeductionGraphStore
    g = DeductionGraphStore(str(tmp_path / "kuzu_r2"))
    yield g
    with contextlib.suppress(Exception):
        g.close()


def test_upsert_relation_missing_endpoint_returns_false(gstore, caplog):
    """P1-3c: 端点缺失不再静默 no-op——返回 False 并记 warning。"""
    with caplog.at_level(logging.WARNING, logger="strategy_forge.storage.graph_store"):
        ok = gstore.upsert_relation("no_such_a", "no_such_b", "制裁")
    assert ok is False
    assert any("端点缺失" in r.getMessage() for r in caplog.records)

    gstore.upsert_entity("e1", "美国", "国家")
    gstore.upsert_entity("e2", "中国", "国家")
    assert gstore.upsert_relation("e1", "e2", "制裁", evidence="ev") is True
    assert gstore.count_relations() == 1


def test_upsert_entity_empty_values_do_not_wipe(gstore):
    """P2-5: 空 name/type/description 不覆盖已有属性；非空正常更新。"""
    gstore.upsert_entity("e1", "美国", "国家", "初始描述")
    gstore.upsert_entity("e1", "", "", "")
    rows = gstore.query("MATCH (e:Entity {id: 'e1'}) RETURN e.name, e.type, e.description")
    assert rows == [["美国", "国家", "初始描述"]]
    gstore.upsert_entity("e1", "美利坚", "", "新描述")
    rows = gstore.query("MATCH (e:Entity {id: 'e1'}) RETURN e.name, e.type, e.description")
    assert rows == [["美利坚", "国家", "新描述"]]


def test_add_event_backslash_and_quote_roundtrip(gstore):
    """P2-4: 描述含反斜杠+单引号时 CREATE 插值转义正确、内容往返无损。"""
    desc = r"路径 C:\temp\file 与 引号' 混合 \\ 结尾"
    gstore.add_event("ev-1", desc, "combat", "2026-01-01T00:00:00")
    rows = gstore.query("MATCH (ev:Event {id: 'ev-1'}) RETURN ev.description")
    assert rows and rows[0][0] == desc


def test_merge_alias_nodes_preserves_evidence_and_skips_selfloop(gstore):
    """P2-6: 边重指携带 evidence；自环不产生临时写放大；别名节点被删除。"""
    gstore.upsert_entity("cid", "美国", "国家")
    gstore.upsert_entity("aid", "华府", "国家")
    gstore.upsert_entity("yid", "中国", "国家")
    assert gstore.upsert_relation("aid", "yid", "制裁", evidence="证据X") is True
    assert gstore.upsert_relation("aid", "aid", "内部", evidence="自环") is True

    merged = gstore.merge_alias_nodes("美国", ["华府"])
    assert merged == 1
    # 别名节点已删除
    assert gstore.query("MATCH (a:Entity {id: 'aid'}) RETURN a.id") == []
    # 出边重指到规范节点且 evidence 保留
    rows = gstore.query(
        "MATCH (c:Entity {id: 'cid'})-[r:RELATES]->(y:Entity) "
        "RETURN r.relation, r.evidence, y.id")
    assert ["制裁", "证据X", "yid"] in rows
    # 自环未迁移（不指向已删除的 aid，也不残留 cid 自环）
    assert all(r[2] != "aid" for r in rows)
    assert all(not (r[2] == "cid" and r[0] == "内部") for r in rows)


# ══════════════════════════════════════════════════════════════════
# P2-7 / P2-8 / P2-9 / P2-10: preprocessor
# ══════════════════════════════════════════════════════════════════

def _bare_preprocessor():
    from strategy_forge.engine.preprocessor import DeductionPreprocessor
    inst = object.__new__(DeductionPreprocessor)
    inst.session_id = "t-round2"
    inst._INDEX_PREFIX_LEN = 200
    return inst


def test_preprocess_dim0_carries_entity_aliases(monkeypatch):
    """P2-7: 嵌入维度探测失败（dim<=0）路径的 PreprocessResult 仍带 entity_aliases。"""
    import strategy_forge.core.tokenizer as tok_mod

    def fake_ne(text, top_k=1000, min_freq=1):
        return {"美国": {"华府"}, "中国": set()}
    monkeypatch.setattr(tok_mod, "extract_named_entities", fake_ne)

    inst = _bare_preprocessor()
    inst._auto_detect_dim = lambda: 0
    res = asyncio.run(inst.preprocess("美国对华制裁。中国反制。"))
    assert res.entity_aliases == {"美国": {"华府"}, "中国": set()}
    assert res.high_freq_entities or res.low_freq_entities


def test_preprocess_freq_excludes_superset_alias_double_count(monkeypatch):
    """P2-8: std_name ⊂ alias 的别名不再与主名 findall 重复计数。"""
    import strategy_forge.core.tokenizer as tok_mod

    # "美国国防部" 包含 std_name "美国"：其每次出现已被主名 findall 计入
    def fake_ne(text, top_k=1000, min_freq=1):
        return {"美国": {"华府", "美国国防部"}}
    monkeypatch.setattr(tok_mod, "extract_named_entities", fake_ne)

    inst = _bare_preprocessor()
    inst._auto_detect_dim = lambda: 0
    res = asyncio.run(inst.preprocess("美国国防部宣布。美国同意。"))
    # findall("美国") = 2；"华府" 0 次；"美国国防部" 被排除（旧版会得 3）
    assert res.entity_frequencies["美国"] == 2


def _mk_event_store(rows, dim=8, table="deduction_events_round2"):
    """真实 sqlite-vec 事件表（内存库）：rows 为含 _vec 键的事件 dict 列表。"""
    from strategy_forge.storage.vector_store import VecStore
    store = VecStore(":memory:")
    store.create_events_table(table, dim=dim)
    for i, r in enumerate(rows):
        payload = {k: v for k, v in r.items() if k != "_distance"}
        payload.setdefault("event_id", f"e{i}")
        payload.setdefault("agent_id", "")
        payload.setdefault("session_id", "round2")
        payload.setdefault("visibility", "public")
        payload.setdefault("participants", "")
        store.add_event_row(table, payload)
    return store, table


def _rows_for_visibility():
    return [
        {"vector": [0.1] * 8, "event_type": "combat", "visibility": "public",
         "content": "公开事件A", "round_number": 1},
        {"vector": [0.1] * 8, "event_type": "combat", "visibility": "private",
         "participants": "美国国防部|观察员甲", "content": "私密-子串误中",
         "round_number": 1},
        {"vector": [0.1] * 8, "event_type": "combat", "visibility": "private",
         "participants": "美国|观察员乙", "content": "私密-精确命中",
         "round_number": 1},
        {"vector": [0.1] * 8, "event_type": "combat", "visibility": "private",
         "participants": "", "content": "私密-行动者命中",
         "agent_id": "美国", "round_number": 1},
    ]


def test_private_event_visibility_exact_match(monkeypatch):
    """P2-9: participants 按 "|" 拆分精确匹配——子串不再越权可见。"""
    from strategy_forge.core.providers import registry
    # 强制纯向量路（隔离混合检索变量，聚焦可见性过滤语义）
    monkeypatch.setitem(registry._data, "event_hybrid", 0)

    inst = _bare_preprocessor()
    store, table = _mk_event_store(_rows_for_visibility())
    inst._db = store
    inst._event_table = table
    inst._dim = 8
    inst._dynamic_cache = {}
    inst._fts_ready = False
    inst._event_fts_ready = False
    inst._event_fts_dirty = False
    inst._sync_embed_single = lambda t: [0.1] * 8

    res_us = inst.retrieve_dynamic_events("查询", top_k=10, min_similarity=0.1,
                                          observer="美国")
    assert "公开事件A" in res_us
    assert "私密-精确命中" in res_us
    assert "私密-行动者命中" in res_us
    assert "私密-子串误中" not in res_us, "observer=美国 不得因子串看到 美国国防部 的私密事件"

    res_obs = inst.retrieve_dynamic_events("查询2", top_k=10, min_similarity=0.1,
                                           observer="观察员甲")
    assert "私密-子串误中" in res_obs  # 精确参与者
    assert "私密-精确命中" not in res_obs
    assert "私密-行动者命中" not in res_obs


def test_dynamic_events_hybrid_path_excludes_directives(monkeypatch):
    """event_hybrid=1 混合检索接线（retrieve_dynamic_events 生产路径）：
    jieba FTS 镜像按需重建 + 向量/FTS 双路排除指令类，不得抛异常或泄漏。
    回归：fts_search 排除分支占位符序错位（k 绑进 NOT IN → datatype
    mismatch）曾被真实数据 E2E 回放捕获，混合路静默降级纯向量。"""
    from strategy_forge.core.providers import registry
    monkeypatch.setitem(registry._data, "event_hybrid", 1)

    inst = _bare_preprocessor()
    rows = [
        {"vector": [0.1] * 8, "event_type": "simulation", "content": "情报交易Alpha",
         "round_number": 1},
        {"vector": [0.1] * 8, "event_type": "simulation", "content": "情报交易Beta",
         "round_number": 2},
        {"vector": [0.1] * 8, "event_type": "immutable_goal", "content": "情报交易目标",
         "priority": 0.9, "round_number": 0},
        {"vector": [0.1] * 8, "event_type": "user_intervention", "content": "情报交易干预",
         "round_number": 3},
    ]
    store, table = _mk_event_store(rows)
    inst._db = store
    inst._event_table = table
    inst._dim = 8
    inst._dynamic_cache = {}
    inst._fts_ready = False
    inst._event_fts_ready = False
    inst._event_fts_dirty = False
    inst._sync_embed_single = lambda t: [0.1] * 8

    res = inst.retrieve_dynamic_events("情报交易", top_k=10, min_similarity=0.1)
    assert "情报交易Alpha" in res
    assert "情报交易Beta" in res
    assert not any("目标" in c or "干预" in c for c in res), \
        f"混合检索不得泄漏指令类事件: {res}"
    assert inst._event_fts_ready is True, "首次混合检索应已建 FTS 镜像"


def test_event_embed_failure_counted_and_warned(caplog):
    """P2-10: 事件嵌入失败 → 计数 + warning（不再仅 debug 静默）。"""
    inst = _bare_preprocessor()
    store, table = _mk_event_store([])
    inst._db = store
    inst._event_table = table
    inst._dim = 8
    inst.event_embed_failures = 0
    inst._event_fts_dirty = False

    def _boom(t):
        raise RuntimeError("embed service down")

    inst._sync_embed_single = _boom
    with caplog.at_level(logging.WARNING, logger="strategy_forge.engine.preprocessor"):
        inst.add_event_memory("某事件内容", "agent1", 1)
    assert inst.event_embed_failures == 1
    assert store.row_count(table) == 0, "嵌入失败不得写入事件表"
    assert any("add_event_memory embed failed" in r.getMessage() for r in caplog.records)


# ══════════════════════════════════════════════════════════════════
# P2-11 / P2-12: rule_engine
# ══════════════════════════════════════════════════════════════════

def test_condition_regex_supports_negative():
    """P2-11: 负号阈值可解析（旧版静默失败 → 规则死亡/幽灵剔除失效）。"""
    from strategy_forge.engine.rule_engine import _CONDITION_RE, RuleEngine
    m = _CONDITION_RE.match("temperature < -5")
    assert m and m.group(1) == "temperature" and m.group(2) == "<"
    assert m.group(3) == "-5"
    parsed = RuleEngine._parse_condition("a > -1 and b < 2.5")
    assert parsed == [[("a", ">", -1.0), ("b", "<", 2.5)]]


def test_parse_failure_logs_warning(caplog):
    """P2-11: 无法解析的原子记去重 WARNING（不再静默丢弃）。"""
    from strategy_forge.engine.rule_engine import RuleEngine
    cond = "zz_probe_unparseable strength > abc"
    with caplog.at_level(logging.WARNING, logger="strategy_forge.engine.rule_engine"):
        parsed = RuleEngine._parse_condition(cond)
    assert parsed == []
    assert any("无法解析" in r.getMessage() for r in caplog.records)
    # 去重：同一条件串再次解析不重复告警
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="strategy_forge.engine.rule_engine"):
        RuleEngine._parse_condition(cond)
    assert not any("无法解析" in r.getMessage() for r in caplog.records)


def _state_with(metrics: dict):
    from strategy_forge.engine.models import EntityState
    return EntityState(id="x", name="X", domain="test", metrics=dict(metrics))


def test_ghost_metric_fail_closed_all_paths():
    """P2-12: 未知指标在三条求值路径均判"不满足"（不再按 0.0 恒真）。"""
    from strategy_forge.engine.rule_engine import RuleEngine
    st = _state_with({"strength": 50})
    # ① 预解析缓存路径：ghost < 5 旧版 0.0<5 → True
    assert RuleEngine._eval_cond_cached([[("ghost_metric", "<", 5.0)]], st) is False
    # ② 原子路径
    assert RuleEngine._eval_atom("ghost_metric < 5", st) is False
    # ③ 非缓存字符串路径
    assert RuleEngine._eval_cond("ghost_metric < 5", st) is False
    # 已知指标正常求值
    assert RuleEngine._eval_cond("strength < 60", st) is True
    # 下划线前缀内部标记维持旧语义（不触发 fail-closed）
    assert RuleEngine._eval_atom("_marker == 0", st) is True


def test_negative_threshold_end_to_end():
    """P2-11+12: 负阈值条件在真实状态上正确求值。"""
    from strategy_forge.engine.rule_engine import RuleEngine
    st = _state_with({"temp": -10.0})
    parsed = RuleEngine._parse_condition("temp < -5 or temp > 50")
    assert RuleEngine._eval_cond_cached(parsed, st) is True
    st2 = _state_with({"temp": 60.0})
    assert RuleEngine._eval_cond_cached(parsed, st2) is True
    st3 = _state_with({"temp": 0.0})
    assert RuleEngine._eval_cond_cached(parsed, st3) is False


def test_post_init_injected_ghost_condition_does_not_fire():
    """P2-12: init 后注入的幽灵指标条件（未过白名单清洗）运行期 fail-closed。"""
    from strategy_forge.engine.rule_engine import RuleEngine
    eng = RuleEngine.from_domain("military")
    st = eng.init_state("e1", "测试")
    eng.pack["conditional_effects"]["zz_probe_ghost"] = {
        "condition": "zz_ghost_metric < 5",
        "self_effects": {"morale": 10.0},
    }
    self_d, _ = eng.compute_deltas("zz_probe", 1.0, None, state=st)
    assert "morale" not in self_d, "幽灵指标条件不得触发效应"
    # 对照：真实指标条件正常触发
    eng.pack["conditional_effects"]["zz_probe_real"] = {
        "condition": "strength < 200",
        "self_effects": {"morale": 10.0},
    }
    self_d2, _ = eng.compute_deltas("zz_probe", 1.0, None, state=st)
    assert self_d2.get("morale", 0) > 0


# ══════════════════════════════════════════════════════════════════
# P2-17: tokenizer
# ══════════════════════════════════════════════════════════════════

def test_extract_keywords_deterministic_tiebreak(monkeypatch):
    """P2-17: 等长关键词按词面字典序 tie-break，不再依赖 set 迭代序。"""
    import strategy_forge.core.tokenizer as tok_mod
    monkeypatch.setattr(tok_mod, "tokenize_words",
                        lambda text: {"beta", "alpha", "gamma", "delta", "ee"})
    kws = tok_mod.extract_keywords("任意测试文本", top_k=5)
    # 长度降序：delta/gamma/alpha(5) → beta(4) → ee(2)；等长组按字典序
    assert kws == ["alpha", "delta", "gamma", "beta", "ee"]
    # 重复调用结果一致（进程内确定性）
    assert tok_mod.extract_keywords("任意测试文本", top_k=5) == kws


def test_extract_keywords_real_jieba_stable():
    """真实 jieba 路径下多次调用稳定（冒烟）。"""
    from strategy_forge.core.tokenizer import extract_keywords
    text = "美国对华制裁与中国反制，北约东扩与欧盟能源政策调整。" * 3
    a = extract_keywords(text, top_k=8)
    b = extract_keywords(text, top_k=8)
    assert a == b


# ══════════════════════════════════════════════════════════════════
# P2-19: ontology
# ══════════════════════════════════════════════════════════════════

def test_inject_mandatory_types_when_full_set():
    """P2-19: 10 种类型（旧版上限）时强制拒收类型仍注入。"""
    from strategy_forge.engine.models import EntityTypeDef, Ontology
    from strategy_forge.engine.ontology import _MANDATORY_DISCARD_TYPES, _inject_mandatory_types

    onto = Ontology(entities=[EntityTypeDef(f"T{i}", f"描述{i}") for i in range(10)],
                    relations=[])
    _inject_mandatory_types(onto)
    names = {e.name for e in onto.entities}
    for mt in _MANDATORY_DISCARD_TYPES:
        assert mt.name in names, f"强制类型 {mt.name} 应被注入"
    assert len(onto.entities) == 10 + len(_MANDATORY_DISCARD_TYPES)


def test_inject_mandatory_types_partial_existing():
    """已存在的强制类型不重复注入，缺的补。"""
    from strategy_forge.engine.models import EntityTypeDef, Ontology
    from strategy_forge.engine.ontology import _MANDATORY_DISCARD_TYPES, _inject_mandatory_types

    first = _MANDATORY_DISCARD_TYPES[0]
    onto = Ontology(
        entities=[EntityTypeDef("国家", "主权国家"), EntityTypeDef(first.name, first.description),
                  EntityTypeDef("人物", "个人")],
        relations=[])
    _inject_mandatory_types(onto)
    names = [e.name for e in onto.entities]
    assert names.count(first.name) == 1, "已存在的强制类型不得重复"
    assert len(onto.entities) == 3 + len(_MANDATORY_DISCARD_TYPES) - 1


# ══════════════════════════════════════════════════════════════════
# P2-20: seed_extractor
# ══════════════════════════════════════════════════════════════════

class _FakeSeedClient:
    def __init__(self, payload):
        self.payload = payload

    async def chat_json(self, messages, system=None, **kwargs):
        return self.payload


def test_seed_ratio_values_rescaled():
    """P2-20: 全部值 ≤1.0（0-1 比例量纲）→ ×100 重标。"""
    from strategy_forge.engine.seed_extractor import extract_seed_metrics
    payload = ('{"entities": [{"name": "A国", "metrics": '
               '{"strength": 0.85, "morale": 0.5}}]}')
    out = asyncio.run(extract_seed_metrics(
        "材料", ["strength", "morale"], _FakeSeedClient(payload)))
    assert out == {"A国": {"strength": 85.0, "morale": 50.0}}


def test_seed_point_scale_untouched():
    """0-100 分制（存在 >1.0 值）不重标；混合量纲同样不动（保守）。"""
    from strategy_forge.engine.seed_extractor import extract_seed_metrics
    payload = ('{"entities": [{"name": "A国", "metrics": '
               '{"strength": 85, "morale": 50}}]}')
    out = asyncio.run(extract_seed_metrics(
        "材料", ["strength", "morale"], _FakeSeedClient(payload)))
    assert out == {"A国": {"strength": 85.0, "morale": 50.0}}

    mixed = ('{"entities": [{"name": "B国", "metrics": '
             '{"strength": 85, "morale": 0.5}}]}')
    out2 = asyncio.run(extract_seed_metrics(
        "材料", ["strength", "morale"], _FakeSeedClient(mixed)))
    assert out2 == {"B国": {"strength": 85.0, "morale": 0.5}}
