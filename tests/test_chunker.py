"""TextChunker 单元测试 — 重点回归中文枚举章节标记「一、二、三、」分块。

本次推演失败根因之一：`_CN_CHAPTER` 旧版只认「第X章/节/回」，不认「一、」
枚举编号，叠加 `_split_by_sections` 的 `is_short_title and not found_any`
限制，导致一份 9 章文档被切成 [284字导言块, 3998字主块]——主块成为单点
故障（一次 LLM 截断/超时即丢失全部核心内容），只余导言块的 3 个边缘实体，
最终阶段3 零 tier1 智能体。修复后应按章均衡分块。
"""
from strategy_forge.core.chunker import TextChunker


def test_cn_enumeration_chapters_split_per_chapter():
    """「一、二、三、…」枚举编号应逐章分块，而非坍缩成 [tiny, mega] 两块。"""
    doc = "\n\n".join(
        f"{num}、{title}\n\n{body}"
        for num, title, body in [
            ("一", "全球格局", "全球地缘政治博弈加剧，经济复苏乏力。" * 3),
            ("二", "大国关系", "中美元首会晤后确立新定位，互动频繁。" * 3),
            ("三", "美伊冲突", "美伊达成谅解备忘录后冲突循环升级。" * 3),
            ("四", "俄乌冲突", "无人机攻防常态化，和谈博弈充满不确定性。" * 3),
            ("五", "欧洲", "G7峰会见证欧洲战略自主的又一次尝试。" * 3),
        ]
    )
    ck = TextChunker(strategy="paragraph", max_chunk_size=6000)
    chunks = ck.chunk(doc, file_type=".txt")
    # 5 章 → 至少 5 块（每章一块），绝非 [tiny, mega] 两块坍缩
    assert len(chunks) >= 5, f"期望按章分块 >=5，实际 {len(chunks)}: {[len(c.content) for c in chunks]}"
    lengths = [len(c.content) for c in chunks]
    # 不应存在「一个退化小块 + 一个吞掉其余全部的大块」的病态分布
    assert max(lengths) < sum(lengths) * 0.75, f"主块占比过高（单点故障风险）: {lengths}"


def test_di_guo_bo_yu_real_document_shape():
    """真实形态回归：多章中文报告分块后各块长度均衡、无 3998 字级 mega 块。"""
    # 模拟「一、…九、」九章结构（每章数百字）
    paras = []
    for i in range(1, 10):
        cn = "一二三四五六七八九"[i - 1]
        paras.append(f"{cn}、章节标题{i}\n\n" + ("正文内容讲述博弈与对抗。" * 20))
    doc = "\n\n".join(paras)
    ck = TextChunker(strategy="paragraph", max_chunk_size=6000)
    chunks = ck.chunk(doc, file_type=".txt")
    assert len(chunks) >= 9
    # 每块都不应超过 max_chunk_size
    assert all(len(c.content) <= 6000 for c in chunks)
    # 不存在「一个块吞掉 >60% 内容」的 mega 块
    total = sum(len(c.content) for c in chunks)
    assert max(len(c.content) for c in chunks) < total * 0.5


def test_inline_enumeration_not_split():
    """行内枚举（非行首）不应被误判为章节标记而过度分块。"""
    doc = "会议讨论了三个问题：一、预算；二、人事；三、规划。" + "背景说明。" * 50
    ck = TextChunker(strategy="paragraph", max_chunk_size=6000)
    chunks = ck.chunk(doc, file_type=".txt")
    # 行内「一、二、三」不在行首 → ^ 锚定不匹配 → 不因枚举而碎裂
    # （文档总长短，应聚成少量块）
    assert len(chunks) <= 3, f"行内枚举不应触发逐条分块: {len(chunks)}"


def test_first_hui_format_still_works():
    """回归：「第一回/第二回」格式（水浒传类）不受新增枚举模式影响。"""
    doc = "\n\n".join(
        f"第{cn}回 回目名称\n\n" + ("正文故事内容。" * 30)
        for cn in ["一", "二", "三"]
    )
    ck = TextChunker(strategy="paragraph", max_chunk_size=1536)
    chunks = ck.chunk(doc, file_type=".txt")
    assert len(chunks) >= 3
    assert all(len(c.content) <= 1536 for c in chunks)
