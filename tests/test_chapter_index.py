"""P1 叙事时序坐标测试：章节解析 / chunk 位置标注 / 溯源 sidecar / 抽取集成。

反事实推演地基（P1-P4）的第一期：
- chapter_index：中文回目解析、章节索引、分支点解析
- chunker：source_pos 真实偏移标注（旧版恒 0 的死元数据）
- GraphProvenance：实体/关系首现坐标 + 逐章描述切面（证据视界基础）
- graph_builder：抽取时记录溯源（chunk 元数据不再丢弃）
"""
import asyncio

import pytest

from strategy_forge.core.chapter_index import (
    annotate_chunks,
    chapter_at,
    cn_to_int,
    parse_chapters,
    resolve_branch_point,
)
from strategy_forge.core.chunker import ChunkResult, TextChunker

# ── 水浒样式测试文本 ──

_SHUIHU = """第一回 张天师祈禳瘟疫 洪太尉误走妖魔
仁宗嘉祐三年三月，天下瘟疫盛行。洪太尉奉旨前往信州龙虎山祈禳。

第二回 王教头私走延安府 九纹龙大闹史家村
话说当时太尉府中走出一个人来。

第三回 史大郎夜走华阴县 鲁提辖拳打镇关西
史进拜别王教头，前往华阴县。

第四回 赵员外重修文殊院 鲁智深大闹五台山
鲁达出家文殊院，不守清规。
"""


# ── cn_to_int ──

@pytest.mark.parametrize("text,expected", [
    ("三", 3), ("十", 10), ("八十二", 82), ("一百二十", 120),
    ("一千", 1000), ("九", 9), ("二十", 20), ("一百零八", 108),
    ("82", 82), ("5", 5),
])
def test_cn_to_int_basic(text, expected):
    assert cn_to_int(text) == expected


@pytest.mark.parametrize("text", ["", "abc", "第回", None])
def test_cn_to_int_invalid(text):
    assert cn_to_int(text) is None


# ── parse_chapters ──

def test_parse_chapters_shuihu_style():
    chapters = parse_chapters(_SHUIHU)
    assert len(chapters) == 4
    assert chapters[0].title.startswith("第一回")
    assert chapters[0].number == 1
    assert chapters[1].number == 2
    assert chapters[3].number == 4
    # 坐标连续且覆盖全文
    assert chapters[0].start == 0
    for a, b in zip(chapters, chapters[1:], strict=False):
        assert a.end == b.start
    assert chapters[-1].end == len(_SHUIHU)
    # 每章含自身正文
    assert "王教头" in _SHUIHU[chapters[1].start:chapters[1].end]


def test_parse_chapters_no_structure():
    """无章节标记（或仅 1 个）→ []，全链路降级无感。"""
    assert parse_chapters("一段没有章节结构的普通文本。" * 10) == []
    assert parse_chapters("第一回 只有一回") == []
    assert parse_chapters("") == []


def test_parse_chapters_western_and_prologue():
    text = ("楔子\n前言部分。\n\nChapter 1\nfirst chapter body.\n\n"
            "Chapter 2\nsecond chapter body.\n")
    chapters = parse_chapters(text)
    assert len(chapters) == 3
    assert chapters[0].title == "楔子"
    assert chapters[0].number is None
    assert chapters[1].number is None  # Chapter N 不解析数字


def test_chapter_at():
    chapters = parse_chapters(_SHUIHU)
    ch = chapter_at(chapters, 0)
    assert ch is not None and ch.index == 0
    # 第三回正文中间
    pos = _SHUIHU.index("史进拜别王教头")
    ch = chapter_at(chapters, pos)
    assert ch is not None and ch.number == 3
    # 越界负数
    assert chapter_at(chapters, -5) is None
    assert chapter_at([], 10) is None


# ── annotate_chunks ──

def test_annotate_chunks_assigns_chapter():
    chunks = [
        ChunkResult(index=0, content="第一回内容", token_estimate=10,
                    source_pos=0),
        ChunkResult(index=1, content="第二回内容", token_estimate=10,
                    source_pos=_SHUIHU.index("第二回")),
    ]
    chapters = parse_chapters(_SHUIHU)
    n = annotate_chunks(chunks, chapters)
    assert n == 2
    assert chunks[0].chapter_index == 0
    assert chunks[1].chapter_index == 1
    assert chunks[1].source_title.startswith("第二回")


def test_annotate_chunks_no_chapters_noop():
    chunks = [ChunkResult(index=0, content="x", token_estimate=1)]
    assert annotate_chunks(chunks, []) == 0
    assert chunks[0].chapter_index == -1


# ── resolve_branch_point ──

def test_resolve_branch_point_forms():
    chapters = parse_chapters(_SHUIHU)
    assert resolve_branch_point(chapters, {"chapter_index": 2}).number == 3
    assert resolve_branch_point(chapters, {"match": "第三回"}).number == 3
    assert resolve_branch_point(chapters, {"number": 4}).index == 3
    assert resolve_branch_point(chapters, "第二回").number == 2
    # 失败形态
    assert resolve_branch_point(chapters, {"chapter_index": 99}) is None
    assert resolve_branch_point(chapters, {"match": "第九十九回"}) is None
    assert resolve_branch_point(chapters, None) is None
    assert resolve_branch_point([], {"chapter_index": 0}) is None


# ── chunker 位置标注 ──

def test_chunker_annotates_source_pos():
    text = _SHUIHU * 3  # 重复放大
    # min_chunk_size 调小避免跨章节合并（本测试关注坐标标注本身）
    chunker = TextChunker(strategy="paragraph", max_chunk_size=200,
                          min_chunk_size=10)
    chunks = chunker.chunk(text, file_type=".txt")
    assert len(chunks) > 2
    prev = -1
    for c in chunks:
        assert c.source_pos >= prev  # 单调不减
        prev = c.source_pos
        # 探针验证：块内容首段确实位于标注偏移处
        probe = c.content.strip()[:20]
        if probe:
            assert probe[:10] in text[c.source_pos:c.source_pos + 200]
    # 端到端：坐标 → 章节标注
    from strategy_forge.core.chapter_index import annotate_chunks, parse_chapters
    chapters = parse_chapters(text)
    annotate_chunks(chunks, chapters)
    assert any(c.chapter_index >= 0 for c in chunks)


def test_chunker_fixed_positions_exact():
    text = "字" * 1000
    chunker = TextChunker(strategy="fixed", chunk_size=100, overlap=0)
    chunks = chunker.chunk(text)
    assert len(chunks) == 10
    # fixed 策略直接记录真实偏移（前向扫描不适用于重叠内容）
    assert [c.source_pos for c in chunks] == [i * 100 for i in range(10)]


# ── GraphProvenance sidecar ──

def test_provenance_record_and_query(tmp_path):
    from strategy_forge.storage.graph_store import GraphProvenance

    prov = GraphProvenance(tmp_path / "provenance.json")
    prov.record_entity("e1", chapter_index=5, chapter_title="第五回",
                       first_pos=500, description="短描述")
    prov.record_entity("e1", chapter_index=2, chapter_title="第二回",
                       first_pos=100, description="更长的描述在这里")
    # 首现坐标收敛到最早
    ent = prov._entities["e1"]
    assert ent["first_pos"] == 100
    assert ent["first_chapter"] == 2
    # facets 按章保留（同章取最长）
    prov.record_entity("e1", chapter_index=5, first_pos=500, description="短")
    facets = {f["chapter"]: f["description"] for f in ent["facets"]}
    assert facets == {2: "更长的描述在这里", 5: "短描述"}

    prov.record_relation("e1", "e2", "结义", chapter_index=3, first_pos=300)
    prov.record_relation("e1", "e2", "结义", chapter_index=7, first_pos=700)
    # 去重保留最早
    assert len(prov._relations) == 1
    assert prov._relations[0]["chapter"] == 3

    # 证据视界查询
    assert prov.entities_up_to(400) == {"e1"}       # e1 首现 100 ≤ 400
    assert prov.entities_up_to(50) == set()          # e1 首现 100 > 50
    assert ("e1", "e2", "结义") in prov.relations_up_to(300)
    assert prov.relations_up_to(200) == set()
    # 视界描述：第 4 回时点只能看到第 2 回 facet（未来第 5 回 facet 不可见）
    assert prov.description_at("e1", 4) == "更长的描述在这里"
    assert prov.description_at("e1", 5) == "更长的描述在这里"
    assert prov.description_at("e1", 1) == ""


def test_provenance_persistence_roundtrip(tmp_path):
    from strategy_forge.storage.graph_store import GraphProvenance

    path = tmp_path / "sub" / "provenance.json"
    p1 = GraphProvenance(path)
    p1.record_entity("e1", chapter_index=1, first_pos=10, description="d")
    p1.save()
    assert path.exists()

    p2 = GraphProvenance(path)
    assert p2.entity_chapter("e1") == 1
    assert p2.description_at("e1", 5) == "d"


def test_graph_store_provenance_integration(tmp_path):
    """DeductionGraphStore 懒加载 sidecar + close 落盘 + 重开可读。"""
    from strategy_forge.storage.graph_store import DeductionGraphStore

    db_dir = tmp_path / "graphs" / "s1" / "kuzu"
    g1 = DeductionGraphStore(db_dir)
    g1.record_entity_provenance("e1", chapter_index=2, chapter_title="第二回",
                                first_pos=200, description="描述")
    g1.record_relation_provenance("e1", "e2", "结义", chapter_index=2,
                                  first_pos=200)
    g1.close()
    prov_file = db_dir.parent / "provenance.json"
    assert prov_file.exists()

    g2 = DeductionGraphStore(db_dir)
    assert g2.provenance.entity_chapter("e1") == 2
    assert g2.provenance.description_at("e1", 2) == "描述"
    assert g2.provenance.relations_up_to(200) == {("e1", "e2", "结义")}
    g2.close()


# ── graph_builder 溯源集成 ──

class _FakeClient:
    def __init__(self, payload):
        self.payload = payload
        self.system = ""
        self.users: list[str] = []

    async def chat_json(self, messages, system=None, **kwargs):
        self.system = system
        self.users.append(messages[0].content)
        return self.payload


class _FakeGraph:
    def __init__(self):
        self.entities: list[tuple] = []
        self.relations: list[tuple] = []
        self.ent_prov: list[tuple] = []
        self.rel_prov: list[tuple] = []

    def upsert_entity(self, eid, name, etype, desc=""):
        self.entities.append((eid, name, etype, desc))

    def upsert_relation(self, sid, tid, rel, weight=1.0, evidence=""):
        self.relations.append((sid, tid, rel, evidence))
        return True

    def record_entity_provenance(self, eid, **kw):
        self.ent_prov.append((eid, kw))

    def record_relation_provenance(self, sid, tid, rel, **kw):
        self.rel_prov.append((sid, tid, rel, kw))


def _noop_log(phase, msg):
    pass


def test_extract_records_provenance_with_chunk_coords():
    """P1: 抽取实体/关系时记录溯源（chunk 元数据不再被丢弃）。"""
    from strategy_forge.engine.graph_builder import _extract_from_chunks, _make_id

    payload = ('{"entities": [{"entity": "宋江", "type": "人物", "description": "及时雨"}],'
               ' "relations": [{"source": "宋江", "target": "晁盖", "relation": "结义",'
               ' "evidence": "忠义堂"}]}')
    client = _FakeClient(payload)
    graph = _FakeGraph()
    chunks = [
        ChunkResult(index=0, content="第一回正文", token_estimate=5,
                    source_pos=0, source_title="第一回", chapter_index=0),
        ChunkResult(index=1, content="第二回正文", token_estimate=5,
                    source_pos=900, source_title="第二回", chapter_index=1),
    ]
    asyncio.run(_extract_from_chunks(
        client=client, chunks=chunks, graph=graph, log_fn=_noop_log,
        entity_types=["人物"], relation_types=["结义"], entity_aliases=None))

    # 实体溯源带 chunk 坐标
    assert len(graph.ent_prov) >= 1
    eid, kw = graph.ent_prov[0]
    assert eid == _make_id("宋江", "")
    assert kw["chapter_index"] in (0, 1)
    assert kw["description"] == "及时雨"
    # 关系溯源
    assert len(graph.rel_prov) >= 1
    sid, tid, rel, rkw = graph.rel_prov[0]
    assert rel == "结义"
    assert "chapter_index" in rkw and "first_pos" in rkw


def test_extract_string_chunks_backward_compatible():
    """纯字符串块（旧调用方）→ 溯源坐标为 -1，不报错。"""
    from strategy_forge.engine.graph_builder import _extract_from_chunks

    payload = '{"entities": [{"entity": "A", "type": "国家", "description": "d"}], "relations": []}'
    client = _FakeClient(payload)
    graph = _FakeGraph()
    stats = asyncio.run(_extract_from_chunks(
        client=client, chunks=["片段文本"], graph=graph, log_fn=_noop_log,
        entity_types=["国家"], relation_types=["结盟"], entity_aliases=None))
    assert stats["entities"] == 1
    assert graph.ent_prov[0][1]["chapter_index"] == -1
    assert graph.ent_prov[0][1]["first_pos"] == -1


def test_extract_without_prov_methods_no_crash():
    """无溯源方法的 graph 替身（test_entity_round2._FakeGraph）不崩溃。"""
    from strategy_forge.engine.graph_builder import _extract_from_chunks

    class _LegacyGraph:
        def __init__(self):
            self.entities = []
            self.relations = []

        def upsert_entity(self, eid, name, etype, desc=""):
            self.entities.append((eid, name, etype, desc))

        def upsert_relation(self, sid, tid, rel, weight=1.0, evidence=""):
            self.relations.append((sid, tid, rel, evidence))
            return True

    payload = '{"entities": [{"entity": "A", "type": "国家", "description": "d"}], "relations": []}'
    client = _FakeClient(payload)
    graph = _LegacyGraph()
    asyncio.run(_extract_from_chunks(
        client=client, chunks=[ChunkResult(index=0, content="t", token_estimate=1)],
        graph=graph, log_fn=_noop_log,
        entity_types=["国家"], relation_types=["结盟"], entity_aliases=None))
    assert len(graph.entities) == 1
