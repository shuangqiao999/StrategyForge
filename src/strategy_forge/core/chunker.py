"""文本分块器 — 智能分层：Markdown 结构感知 + 递归中文标点分割"""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass
class ChunkResult:
    """单个分块结果"""

    index: int
    content: str
    token_estimate: int
    source_title: str = ""
    source_pos: int = 0
    overlap_from: int | None = None  # 元数据 overlap：指向前一个 chunk 的 index
    chapter_index: int = -1          # 所属章节序号（chapter_index.parse_chapters 标注；-1=未知）


class TextChunker:
    """智能分层文本分块器，支持 Markdown 结构感知和中文标点递归分割。

    Usage:
        chunker = TextChunker(strategy="paragraph", max_chunk_size=1536)
        chunks = chunker.chunk(text)                        # plain text
        chunks = chunker.chunk(text, file_type=".md")       # markdown
    """

    # 递归分割优先级：段落 → 换行 → 中文句子结束符 → 中文分隔符 → 英文标点 → 空格 → 字符
    _CN_SEPARATORS = [
        "\n\n",
        "\n",
        "\u3002",  # 。
        "\uff01",  # ！
        "\uff1f",  # ？
        "\uff1b",  # ；
        "\uff0c",  # ，
        "\u3001",  # 、
        "\uff1a",  # ：
        ".", "!", "?", ";",
        " ",
        "",
    ]

    # Markdown 结构保护：不切断这些块
    _MD_CODE_FENCE = re.compile(r"^(```|~~~)")
    _MD_TABLE_ROW = re.compile(r"^\s*\|.*\|$")
    _MD_TABLE_SEP = re.compile(r"^\s*\|[-: ]+\|$")
    _MD_HEADING = re.compile(r"^(#{1,6})\s+")

    # 纯文本的章节/段首标记
    _CN_CHAPTER = re.compile(
        r'(第[零一二三四五六七八九十百千万\d]+[章节回])'
        r'|(Chapter\s+\d+)'
        r'|(PART\s+\d+)'
        # 中文数字枚举章节标记「一、二、三、…」：常见于中文报告/地缘分析文档。
        # ^ 锚定行首，避免误匹配行内枚举（如"措施：一、预算；二、人事"同行出现）。
        # 旧版缺失此模式 → 9 章文档只认前两个短标题为分界，被切成 [284字导言,
        # 3998字主块]，主块成为单点故障（一次 LLM 截断/超时即丢失全部核心内容）。
        r'|^([一二三四五六七八九十百]+、)',
        re.IGNORECASE,
    )

    def __init__(
        self,
        strategy: str = "paragraph",
        chunk_size: int = 500,
        overlap: int = 50,
        max_chunk_size: int = 1536,
        min_chunk_size: int = 50,
    ) -> None:
        self.strategy = strategy
        self.chunk_size = max(1, chunk_size)
        self.overlap = min(overlap, max_chunk_size - 1) if overlap > 0 else 0
        self.max_chunk_size = max(32, max_chunk_size)
        self.min_chunk_size = max(1, min_chunk_size)

    def chunk(self, text: str, file_type: str = ".txt") -> list[ChunkResult]:
        if self.strategy == "fixed":
            return self._chunk_fixed(text)

        if file_type in (".md", ".markdown"):
            chunks = self._chunk_markdown(text)
        else:
            # 纯文本也尝试按章节/段首标记分段，复用 Markdown 的结构感知
            sections = self._split_by_sections(text)
            if len(sections) > 1:
                chunks = self._chunk_sections(sections)
            else:
                chunks = self._chunk_recursive(text)

        chunks = self._merge_small_chunks(chunks)
        if self.overlap > 0:
            # 元数据 overlap：只记录前后关联，不复制内容到当前块
            chunks = self._add_metadata_overlap(chunks)
        # 叙事时序坐标（P1）：标注每块在原文中的起始偏移——章节归属/证据
        # 视界/分支点解析都依赖它。旧版 source_pos 恒为 0（元数据死代码）。
        chunks = self._annotate_positions(chunks, text)
        return chunks

    # ------------------------------------------------------------------
    # position annotation (narrative coordinates)
    # ------------------------------------------------------------------

    def _annotate_positions(self, chunks: list[ChunkResult], text: str) -> list[ChunkResult]:
        """为每个 chunk 标注 source_pos（原文起始偏移）。

        块序列与原文顺序一致且内容互不重叠（overlap 仅元数据），故用
        前向游标扫描：每块取内容前段做探针 find。合并块（_merge_small_
        chunks 以 \\n\\n 拼接）取首段做探针——拼接分隔符不在原文中。
        探针未命中（极端情况：空白规整化差异）时退化为游标推进，不中断。
        """
        cursor = 0
        n = len(text)
        for c in chunks:
            if c.source_pos > 0:
                # fixed 策略已写入真实偏移——跳过重扫（仅推进游标语义不适用，
                # 该块位置已可信）
                continue
            content = c.content or ""
            probe = re.split(r"\n{2,}", content, maxsplit=1)[0].strip()[:64]
            if not probe:
                probe = content.strip()[:24]
            idx = text.find(probe, cursor) if probe else -1
            if idx < 0 and len(probe) > 24:
                idx = text.find(probe[:24], cursor)
            if 0 <= idx < n:
                c.source_pos = idx
                cursor = idx + 1
            else:
                # 兜底：不中断顺序标注（宁可近似也不丢坐标）
                c.source_pos = min(cursor, n)
        return chunks

    # ------------------------------------------------------------------
    # fixed
    # ------------------------------------------------------------------

    def _chunk_fixed(self, text: str) -> list[ChunkResult]:
        chunks: list[ChunkResult] = []
        step = max(1, self.chunk_size - self.overlap)
        start = 0
        i = 0
        while start < len(text):
            end = min(start + self.chunk_size, len(text))
            chunk_text = text[start:end]
            if chunk_text.strip():
                chunks.append(ChunkResult(
                    index=i,
                    content=chunk_text,
                    token_estimate=_estimate_tokens(chunk_text),
                    # fixed 策略内容天然重叠，前向游标扫描不适用——直接记录
                    # 真实偏移（_annotate_positions 会跳过已标注的块）
                    source_pos=start,
                ))
                i += 1
            start += step
        return chunks

    # ------------------------------------------------------------------
    # recursive (plain text)
    # ------------------------------------------------------------------

    def _chunk_recursive(self, text: str) -> list[ChunkResult]:
        chunks: list[ChunkResult] = []
        i = 0
        for piece in self._split_recursive(text, self._CN_SEPARATORS):
            piece = piece.strip()
            if piece:
                chunks.append(ChunkResult(
                    index=i,
                    content=piece,
                    token_estimate=_estimate_tokens(piece),
                ))
                i += 1
        return chunks

    def _split_recursive(self, text: str, separators: list[str]) -> list[str]:
        if not text:
            return []

        if len(text) <= self.max_chunk_size:
            return [text]

        for sep in separators:
            if not sep:
                continue
            idx = text.rfind(sep, 0, self.max_chunk_size)
            if idx <= 0:
                continue
            split_pos = idx + len(sep)
            before = text[:split_pos]
            after = text[split_pos:]
            result: list[str] = []
            result.extend(self._split_recursive(before, separators))
            result.extend(self._split_recursive(after, separators))
            return result

        result: list[str] = []
        pos = 0
        while pos < len(text):
            end = min(pos + self.max_chunk_size, len(text))
            # Attempt to find a natural boundary (space/punctuation) near the cut point
            if end < len(text):
                for candidate in range(end, max(pos, end - 40), -1):
                    if text[candidate] in " ,.!?;:\u3002\uff0c\u3001\uff1b\uff1f\uff01\uff1a\n":
                        end = candidate + 1
                        break
            result.append(text[pos:end])
            pos = end
        return result

    # ------------------------------------------------------------------
    # markdown structure-aware
    # ------------------------------------------------------------------

    def _chunk_markdown(self, text: str) -> list[ChunkResult]:
        """Markdown 结构感知分块：按标题切分 → 保护代码块/表格 → 内部递归分割。"""
        sections = self._split_by_headings(text)
        chunks: list[ChunkResult] = []
        i = 0

        for section in sections:
            section = section.strip()
            if not section:
                continue
            if len(section) <= self.max_chunk_size:
                chunks.append(ChunkResult(
                    index=i,
                    content=section,
                    token_estimate=_estimate_tokens(section),
                ))
                i += 1
            else:
                subs = self._chunk_section_with_protected_blocks(section)
                for sub in subs:
                    sub = sub.strip()
                    if sub:
                        chunks.append(ChunkResult(
                            index=i,
                            content=sub,
                            token_estimate=_estimate_tokens(sub),
                        ))
                        i += 1
        return chunks

    def _split_by_headings(self, text: str) -> list[str]:
        """按 H1/H2 标题分割文档。H3+ 子标题保持在所属节内。"""
        lines = text.split("\n")
        sections: list[list[str]] = []
        current: list[str] = []
        in_code = False

        for line in lines:
            stripped = line.rstrip("\r")

            if self._MD_CODE_FENCE.match(stripped):
                in_code = not in_code
                current.append(line)
                continue

            if in_code:
                current.append(line)
                continue

            m = self._MD_HEADING.match(stripped)
            if m:
                level = len(m.group(1))
                if level <= 2 and current:
                    sections.append(current)
                    current = []
                current.append(line)
                continue

            current.append(line)

        if current:
            sections.append(current)

        return ["\n".join(sec).strip() for sec in sections if sec]

    def _chunk_section_with_protected_blocks(self, section: str) -> list[str]:
        """对长 section 进行递归分割，但保护代码块和表格不被切断。"""
        lines = section.split("\n")
        result: list[str] = []
        buffer: list[str] = []
        buf_len = 0
        in_code = False

        for line in lines:
            stripped = line.rstrip("\r")

            # 代码块保护
            if self._MD_CODE_FENCE.match(stripped):
                if in_code:
                    buffer.append(stripped)
                    buf_len += len(stripped)
                    in_code = False
                    # 完整代码块结束 — 保护它不被后续合并
                    if buffer and buf_len >= self.max_chunk_size:
                        result.extend(self._finalize_buffer(buffer))
                        buffer, buf_len = [], 0
                    continue
                else:
                    # flush buffer before code block
                    if buffer:
                        result.extend(self._finalize_buffer(buffer))
                        buffer, buf_len = [], 0
                    in_code = True
                    buffer.append(stripped)
                    buf_len += len(stripped)
                    continue

            if in_code:
                buffer.append(stripped)
                buf_len += len(stripped)
                continue

            # 表格行保护
            if self._MD_TABLE_ROW.match(stripped) or self._MD_TABLE_SEP.match(stripped):
                buffer.append(stripped)
                buf_len += len(stripped)
                continue

            # 普通行：检查是否需要 flush
            line_len = len(stripped)
            if buf_len + line_len > self.max_chunk_size and buffer:
                result.extend(self._finalize_buffer(buffer))
                buffer, buf_len = [], 0

            buffer.append(stripped)
            buf_len += line_len

        if buffer:
            result.extend(self._finalize_buffer(buffer))

        return result

    def _finalize_buffer(self, lines: list[str]) -> list[str]:
        """将缓冲区内容输出为块。如果超限则递归分割，否则保持整体。"""
        text = "\n".join(lines)
        if len(text) <= self.max_chunk_size:
            return [text]
        return self._split_recursive(text, self._CN_SEPARATORS)

    # ------------------------------------------------------------------
    # plain-text section-aware
    # ------------------------------------------------------------------

    def _split_by_sections(self, text: str) -> list[tuple[str, str]]:
        """按章节/段首标记分割纯文本，返回 [(section_title, section_body), ...]。
        若未找到章节标记，返回 [("", text)]。
        """
        lines = text.split("\n")
        sections: list[tuple[str, str]] = []
        current_title = ""
        current_lines: list[str] = []
        found_any = False

        for line in lines:
            stripped = line.strip()
            if not stripped:
                current_lines.append(line)
                continue

            is_chapter = bool(self._CN_CHAPTER.search(stripped))
            # 章节标记或短行非句末 → 可能是节标题
            is_short_title = (
                not is_chapter
                and len(stripped) <= 40
                and not stripped.endswith("。")
                and not stripped.endswith(".")
                and not stripped.endswith("！")
                and not stripped.endswith("，")
            )

            if is_chapter or (is_short_title and not found_any):
                if found_any or current_title:
                    if current_lines:
                        sections.append((current_title, "\n".join(current_lines)))
                    current_title = stripped
                    current_lines = []
                    found_any = True
                    continue
                else:
                    if current_title:
                        current_lines.append(line)
                    else:
                        current_title = stripped
                    continue
            current_lines.append(line)

        if current_lines:
            sections.append((current_title, "\n".join(current_lines)))
        elif current_title and not found_any:
            sections.append(("", text))

        return sections if len(sections) > 1 else [("", text)]

    def _chunk_sections(self, sections: list[tuple[str, str]]) -> list[ChunkResult]:
        """对章节分段的纯文本，每节走递归分割，并携带标题元数据。"""
        chunks: list[ChunkResult] = []
        i = 0
        for title, body in sections:
            sub = self._chunk_recursive(body)
            for c in sub:
                c.index = i
                if title:
                    c.source_title = title
                i += 1
            chunks.extend(sub)
        return chunks

    # ------------------------------------------------------------------
    # metadata overlap (no content duplication)
    # ------------------------------------------------------------------

    def _add_metadata_overlap(self, chunks: list[ChunkResult]) -> list[ChunkResult]:
        """给每个 chunk 标记前一个 chunk 的 index，语义检索时可按需回溯上下文。
        不复制内容，避免索引膨胀。
        """
        if len(chunks) <= 1 or self.overlap <= 0:
            return chunks
        for i in range(1, len(chunks)):
            chunks[i].overlap_from = chunks[i - 1].index
        return chunks

    # ------------------------------------------------------------------
    # merge & overlap (kept for backward compat)
    # ------------------------------------------------------------------

    def _merge_small_chunks(self, chunks: list[ChunkResult]) -> list[ChunkResult]:
        if len(chunks) <= 1:
            return chunks

        merged: list[ChunkResult] = []
        for c in chunks:
            if len(c.content) < self.min_chunk_size and merged:
                prev = merged[-1]
                if len(prev.content) + len(c.content) + 2 <= self.max_chunk_size:
                    new_content = prev.content + "\n\n" + c.content
                    merged[-1] = ChunkResult(
                        index=prev.index,
                        content=new_content,
                        token_estimate=_estimate_tokens(new_content),
                        source_title=prev.source_title or c.source_title,
                        source_pos=prev.source_pos,
                        overlap_from=prev.overlap_from,
                    )
                    continue
            merged.append(c)

        for idx, c in enumerate(merged):
            c.index = idx
        return merged

    def _add_overlap(self, chunks: list[ChunkResult]) -> list[ChunkResult]:
        if len(chunks) <= 1 or self.overlap <= 0:
            return chunks

        result: list[ChunkResult] = [chunks[0]]
        for i in range(1, len(chunks)):
            c = chunks[i]
            prev = result[-1]
            prev_tail = prev.content
            ov = min(self.overlap, len(prev_tail))
            if len(c.content) + ov <= self.max_chunk_size:
                overlap_text = prev_tail[-ov:]
                new_content = overlap_text + "\n" + c.content
                result.append(ChunkResult(
                    index=i,
                    content=new_content,
                    token_estimate=_estimate_tokens(new_content),
                ))
            else:
                result.append(c)

        for idx, c in enumerate(result):
            c.index = idx
        return result


# ------------------------------------------------------------------
# helpers
# ------------------------------------------------------------------


def _estimate_tokens(text: str) -> int:
    """估算 token 数量（中文字符 ≈ 1 token，英文约 3 字符/token）。"""
    chinese_chars = len(re.findall(r"[\u4e00-\u9fff]", text))
    other_chars = len(text) - chinese_chars
    return chinese_chars + (other_chars // 3)
