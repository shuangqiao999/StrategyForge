"""章节索引 — 长文本的叙事时序坐标。

长篇小说（如《水浒传》整本收录）需要"这段话出自第几回"的坐标：
  - 分块携带章节元数据（chunk → 回目）
  - 图谱实体/关系携带首现章节（叙事时序溯源）
  - 书籍会话据此构建章节索引（章节列表 / 摄入坐标）

本模块只做确定性解析（正则 + 中文数字），不依赖 LLM。
"""
from __future__ import annotations

import re
from dataclasses import dataclass

# 回目/章节标记：行首（允许前导空白）"第X回/章/节/卷/集"。
# 中文数字覆盖到"千"（水浒 120 回 → 一百二十；兼容阿拉伯数字）。
_CH_MARKER = re.compile(
    r"^\s{0,8}(第\s*[零一二三四五六七八九十百千两0-9]{1,10}\s*[回章节卷集])"
    r"\s*[、.．:：]?\s*(.{0,60})$"
)
# 西文/混排标记：Chapter 3 / Part 2 / 楔子 / 引子
_WEST_MARKER = re.compile(r"^\s{0,8}(Chapter\s+\d+|PART\s+\d+)", re.IGNORECASE)
_PROLOGUE_MARKER = re.compile(r"^\s{0,8}(楔子|引子|序[章言]?|后记)")

_CN_DIGITS = {
    "零": 0, "一": 1, "二": 2, "两": 2, "三": 3, "四": 4,
    "五": 5, "六": 6, "七": 7, "八": 8, "九": 9,
}
_CN_UNITS = {"十": 10, "百": 100, "千": 1000}


def cn_to_int(s: str) -> int | None:
    """中文数字 → 整数（支持到千位）。"一百二十"→120，"八"→8，"十"→10。

    无法解析（含未知字符）返回 None。阿拉伯数字直接转换。
    """
    s = (s or "").strip()
    if not s:
        return None
    if s.isdigit():
        return int(s)
    if s.isascii() and s.isnumeric():
        try:
            return int(s)
        except ValueError:
            return None
    total = 0
    section = 0
    seen = False
    for ch in s:
        if ch in _CN_DIGITS:
            section = _CN_DIGITS[ch]
            seen = True
        elif ch in _CN_UNITS:
            unit = _CN_UNITS[ch]
            if section == 0:
                section = 1  # "十..." 省略了一
            total += section * unit
            section = 0
            seen = True
        else:
            return None
    if not seen:
        return None
    return total + section


@dataclass
class Chapter:
    """一个叙事章节单元（文本位置坐标）。"""

    index: int          # 0 起的全局序号（按出现顺序）
    title: str          # 标记行文本（如 "第八十二回" 或含副标题）
    number: int | None  # 解析出的回目数字（"第八十二回"→82）；无法解析为 None
    start: int          # 起始字符偏移（含）
    end: int            # 结束字符偏移（ exclusive，下一章 start 或全文末尾）

    def to_dict(self) -> dict:
        return {"index": self.index, "title": self.title,
                "number": self.number, "start": self.start, "end": self.end}

    @property
    def length(self) -> int:
        return max(0, self.end - self.start)


def parse_chapters(text: str) -> list[Chapter]:
    """扫描全文的行首章节标记，构建章节索引。

    找到 ≥2 个标记才认定为"有章节结构的文本"（单个标记多为误匹配）；
    否则返回 []（调用方按"无章节"降级——不阻断任何功能）。
    """
    if not text:
        return []
    marks: list[tuple[int, str, int | None]] = []  # (pos, title, number)
    pos = 0
    for line in text.splitlines(keepends=True):
        stripped = line.strip()
        if stripped:
            m = _CH_MARKER.match(line)
            if m:
                title = stripped[:64]
                # 从标记串里抓数字段解析回目（"第八十二回"→82）
                num_m = re.search(r"[零一二三四五六七八九十百千两0-9]{1,10}", m.group(1))
                num = cn_to_int(num_m.group(0)) if num_m else None
                marks.append((pos, title, num))
            elif _WEST_MARKER.match(line) or _PROLOGUE_MARKER.match(line):
                marks.append((pos, stripped[:64], None))
        pos += len(line)
    if len(marks) < 2:
        return []
    chapters: list[Chapter] = []
    n = len(text)
    for i, (start, title, num) in enumerate(marks):
        end = marks[i + 1][0] if i + 1 < len(marks) else n
        chapters.append(Chapter(index=i, title=title, number=num,
                                start=start, end=end))
    return chapters


def chapter_at(chapters: list[Chapter], pos: int) -> Chapter | None:
    """返回包含字符偏移 pos 的章节；pos 落在首章之前/越界返回 None/末章。"""
    if not chapters:
        return None
    if pos < 0:
        return None
    lo, hi = 0, len(chapters) - 1
    # 二分：找最后一个 start <= pos 的章节
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if chapters[mid].start <= pos:
            lo = mid
        else:
            hi = mid - 1
    return chapters[lo]


def annotate_chunks(chunks: list, chapters: list[Chapter]) -> int:
    """给 ChunkResult 列表标注 chapter_index / source_title（就地修改）。

    依据 chunk.source_pos 定位所属章节；无章节（chapters=[]）时不修改。
    返回成功标注的块数。
    """
    if not chapters or not chunks:
        return 0
    n = 0
    for c in chunks:
        pos = int(getattr(c, "source_pos", 0) or 0)
        ch = chapter_at(chapters, pos)
        if ch is None:
            continue
        c.chapter_index = ch.index
        if not getattr(c, "source_title", ""):
            c.source_title = ch.title
        n += 1
    return n
