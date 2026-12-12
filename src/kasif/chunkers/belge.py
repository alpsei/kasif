"""Markdown ve düz metin dosyalarını başlık/paragraf sınırlarına göre parçalar."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re

_HEADING_RE = re.compile(r"^\s*#{1,6}\s+\S")


@dataclass(frozen=True)
class TextChunk:
    """Satır aralığıyla birlikte tek bir metin parçası (1-tabanlı, dahil)."""

    start_line: int
    end_line: int
    text: str


@dataclass(frozen=True)
class _Block:
    start_line: int
    end_line: int
    text: str
    word_count: int
    is_heading: bool


def _word_count(text: str) -> int:
    return len(text.split())


def _parse_blocks(lines: list[str]) -> list[_Block]:
    blocks: list[_Block] = []
    buf_lines: list[str] = []
    buf_start = 0

    def flush() -> None:
        nonlocal buf_lines, buf_start
        if not buf_lines:
            return
        text = "\n".join(buf_lines)
        blocks.append(
            _Block(
                start_line=buf_start,
                end_line=buf_start + len(buf_lines) - 1,
                text=text,
                word_count=_word_count(text),
                is_heading=False,
            )
        )
        buf_lines = []
        buf_start = 0

    for line_no, line in enumerate(lines, start=1):
        if not line.strip():
            flush()
            continue

        if _HEADING_RE.match(line):
            flush()
            blocks.append(
                _Block(
                    start_line=line_no,
                    end_line=line_no,
                    text=line,
                    word_count=_word_count(line),
                    is_heading=True,
                )
            )
            continue

        if not buf_lines:
            buf_start = line_no
        buf_lines.append(line)

    flush()
    return blocks


def _split_oversized_block(
    block: _Block, max_words: int, overlap_words: int
) -> list[_Block]:
    if block.word_count <= max_words:
        return [block]

    block_lines = block.text.splitlines()
    if len(block_lines) > 1:
        sub_blocks: list[_Block] = []
        cur_lines: list[str] = []
        cur_start = block.start_line
        cur_words = 0

        for offset, line in enumerate(block_lines):
            line_no = block.start_line + offset
            lw = _word_count(line)

            if lw > max_words:
                if cur_lines:
                    text = "\n".join(cur_lines)
                    sub_blocks.append(
                        _Block(cur_start, line_no - 1, text, cur_words, False)
                    )
                    cur_lines = []
                    cur_words = 0
                single_line_block = _Block(line_no, line_no, line, lw, False)
                sub_blocks.extend(
                    _split_single_line(single_line_block, max_words, overlap_words)
                )
                cur_start = line_no + 1
                continue

            if cur_lines and cur_words + lw > max_words:
                text = "\n".join(cur_lines)
                sub_blocks.append(
                    _Block(cur_start, line_no - 1, text, cur_words, False)
                )
                cur_lines = [line]
                cur_start = line_no
                cur_words = lw
            else:
                if not cur_lines:
                    cur_start = line_no
                cur_lines.append(line)
                cur_words += lw

        if cur_lines:
            text = "\n".join(cur_lines)
            sub_blocks.append(
                _Block(cur_start, block.end_line, text, cur_words, False)
            )
        return sub_blocks

    return _split_single_line(block, max_words, overlap_words)


def _split_single_line(
    block: _Block, max_words: int, overlap_words: int
) -> list[_Block]:
    words = block.text.split()
    step = max(1, max_words - overlap_words)
    pieces: list[_Block] = []
    for start in range(0, len(words), step):
        window = words[start : start + max_words]
        if not window:
            break
        text = " ".join(window)
        pieces.append(
            _Block(block.start_line, block.end_line, text, len(window), False)
        )
        if start + max_words >= len(words):
            break
    return pieces


def _select_overlap(blocks: list[_Block], overlap_words: int) -> list[_Block]:
    if overlap_words <= 0 or len(blocks) <= 1:
        return []

    selected: list[_Block] = []
    total = 0
    for block in reversed(blocks[1:]):
        if block.is_heading:
            break
        if total + block.word_count > overlap_words and selected:
            break
        if block.word_count > overlap_words:
            break
        selected.append(block)
        total += block.word_count
    selected.reverse()
    return selected


def _make_chunk(blocks: list[_Block]) -> TextChunk:
    return TextChunk(
        start_line=blocks[0].start_line,
        end_line=blocks[-1].end_line,
        text="\n\n".join(b.text for b in blocks),
    )


def chunk_text(
    text: str,
    *,
    min_words: int = 200,
    max_words: int = 400,
    overlap_words: int = 40,
) -> list[TextChunk]:
    """Metni başlık/paragraf sınırlarını koruyarak parçalara böler."""
    if min_words <= 0 or max_words < min_words:
        raise ValueError("min_words pozitif olmalı ve max_words >= min_words olmalıdır.")
    if overlap_words < 0 or overlap_words >= max_words:
        raise ValueError("overlap_words 0 ile max_words arasında olmalıdır.")

    if not text.strip():
        return []

    raw_blocks = _parse_blocks(text.splitlines())
    blocks: list[_Block] = []
    for block in raw_blocks:
        blocks.extend(_split_oversized_block(block, max_words, overlap_words))

    chunks: list[TextChunk] = []
    current: list[_Block] = []
    current_words = 0

    for block in blocks:
        should_split_for_heading = (
            block.is_heading and current and current_words >= min_words
        )
        should_split_for_size = current and (current_words + block.word_count > max_words)

        if should_split_for_heading or should_split_for_size:
            chunks.append(_make_chunk(current))
            overlap = [] if block.is_heading else _select_overlap(current, overlap_words)
            if overlap and sum(b.word_count for b in overlap) + block.word_count <= max_words:
                current = list(overlap)
                current_words = sum(b.word_count for b in current)
            else:
                current = []
                current_words = 0

        current.append(block)
        current_words += block.word_count

    if current:
        chunks.append(_make_chunk(current))

    return chunks


def chunk_document(
    path: str | Path,
    *,
    min_words: int = 200,
    max_words: int = 400,
    overlap_words: int = 40,
) -> list[TextChunk]:
    """Bir .md veya .txt dosyasını okuyup parçalara böler."""
    file_path = Path(path)
    text = file_path.read_text(encoding="utf-8", errors="replace")
    return chunk_text(
        text,
        min_words=min_words,
        max_words=max_words,
        overlap_words=overlap_words,
    )
