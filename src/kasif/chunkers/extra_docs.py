"""Excel (.xlsx), CSV (.csv), HTML (.html/.htm) ve PowerPoint (.pptx) okuyucuları."""

from __future__ import annotations

import csv
import io
from pathlib import Path
from typing import Any

from kasif.chunkers.belge import TextChunk
from kasif.chunkers.pdf_docx import (
    OptionalDependencyError,
    _UnitBlock,
    _chunk_units,
    _word_count,
)

DEFAULT_MAX_SLIDES_PER_CHUNK = 2
_HTML_STRIP_TAGS = ("script", "style", "noscript", "svg", "template", "iframe")
_HTML_HEADING_TAGS = frozenset({"h1", "h2", "h3", "h4", "h5", "h6"})
_HTML_BLOCK_TAGS = frozenset(
    {"h1", "h2", "h3", "h4", "h5", "h6", "p", "li", "blockquote", "pre", "tr", "dt", "dd"}
)


def _clean_cell(value: Any) -> str:
    if value is None:
        return ""
    return " ".join(str(value).split())


def _format_row_with_headers(cells: list[str], headers: list[str]) -> str:
    if headers:
        pairs: list[str] = []
        for idx, val in enumerate(cells):
            if not val:
                continue
            col = headers[idx] if idx < len(headers) and headers[idx] else f"Sütun {idx + 1}"
            pairs.append(f"{col}: {val}")
        if pairs:
            return " | ".join(pairs)
    return " | ".join(cell for cell in cells if cell)


def _detect_csv_delimiter(sample: str) -> str:
    try:
        dialect = csv.Sniffer().sniff(sample, delimiters=",;\t|")
        return dialect.delimiter
    except csv.Error:
        first_line = sample.splitlines()[0] if sample.splitlines() else ""
        if first_line.count(";") > first_line.count(","):
            return ";"
        if first_line.count("\t") > first_line.count(","):
            return "\t"
        return ","


def _read_csv_all_rows(path: Path) -> list[tuple[int, list[str]]]:
    raw_text = path.read_text(encoding="utf-8-sig", errors="replace")
    if not raw_text.strip():
        return []
    delimiter = _detect_csv_delimiter(raw_text[:4096])
    reader = csv.reader(io.StringIO(raw_text), delimiter=delimiter)
    rows: list[tuple[int, list[str]]] = []
    for row_no, raw_row in enumerate(reader, start=1):
        cleaned = [_clean_cell(cell) for cell in raw_row]
        if any(cleaned):
            rows.append((row_no, cleaned))
    return rows


def extract_csv(
    path: str | Path,
    *,
    min_words: int = 200,
    max_words: int = 400,
    overlap_words: int = 40,
) -> list[TextChunk]:
    """CSV dosyasını başlık-değer satır blokları halinde parçalar."""
    file_path = Path(path)
    rows = _read_csv_all_rows(file_path)
    if not rows:
        return []

    first_row_no, headers = rows[0]
    blocks: list[_UnitBlock] = [
        _UnitBlock(
            start_pos=first_row_no,
            end_pos=first_row_no,
            text=f"# Tablo: {file_path.name}\nBaşlıklar: {' | '.join(h for h in headers if h)}",
            word_count=_word_count(" ".join(headers)) + 3,
            is_heading=True,
        )
    ]

    for row_no, cells in rows[1:]:
        line_text = _format_row_with_headers(cells, headers)
        if not line_text:
            continue
        blocks.append(
            _UnitBlock(
                start_pos=row_no,
                end_pos=row_no,
                text=line_text,
                word_count=_word_count(line_text),
                is_heading=False,
            )
        )

    return _chunk_units(
        blocks,
        min_words=min_words,
        max_words=max_words,
        overlap_words=overlap_words,
    )


def read_csv_rows(path: str | Path, start_row: int, end_row: int) -> str:
    """CSV dosyasının belirtilen 1-tabanlı satır aralığını okur."""
    file_path = Path(path)
    rows = _read_csv_all_rows(file_path)
    selected = [(row_no, cells) for row_no, cells in rows if start_row <= row_no <= end_row]
    if not selected:
        return f"{file_path}: belirtilen satır aralığında içerik yok."
    headers = rows[0][1] if rows else []
    lines = [
        f"{row_no}: {' | '.join(cells)}"
        if row_no == rows[0][0]
        else f"{row_no}: {_format_row_with_headers(cells, headers)}"
        for row_no, cells in selected
    ]
    return f"{file_path} (satır {selected[0][0]}-{selected[-1][0]}):\n" + "\n".join(lines)


def _import_openpyxl() -> Any:
    try:
        import openpyxl
    except ImportError as exc:
        raise OptionalDependencyError(
            "Excel (.xlsx) desteği için openpyxl paketi gereklidir: `pip install openpyxl`."
        ) from exc
    return openpyxl


def _iter_xlsx_logical_rows(path: Path) -> list[tuple[int, str, str, bool]]:
    """Tüm çalışma sayfalarından (satır_no, sayfa_adı, metin, başlık_mı) listesi üretir."""
    openpyxl = _import_openpyxl()
    wb = openpyxl.load_workbook(str(path), read_only=True, data_only=True)
    items: list[tuple[int, str, str, bool]] = []
    counter = 0
    try:
        for sheet_name in wb.sheetnames:
            ws = wb[sheet_name]
            headers: list[str] = []
            sheet_started = False
            for raw_row in ws.iter_rows(values_only=True):
                cells = [_clean_cell(val) for val in raw_row]
                if not any(cells):
                    continue
                counter += 1
                if not sheet_started:
                    sheet_started = True
                    headers = cells
                    header_text = f"# Sayfa: {sheet_name}\nBaşlıklar: {' | '.join(c for c in headers if c)}"
                    items.append((counter, sheet_name, header_text, True))
                else:
                    row_text = _format_row_with_headers(cells, headers)
                    if row_text:
                        items.append((counter, sheet_name, row_text, False))
    finally:
        wb.close()
    return items


def extract_xlsx(
    path: str | Path,
    *,
    min_words: int = 200,
    max_words: int = 400,
    overlap_words: int = 40,
) -> list[TextChunk]:
    """Excel (.xlsx) çalışma kitabını sayfa ve satır bazında parçalar."""
    file_path = Path(path)
    rows = _iter_xlsx_logical_rows(file_path)
    if not rows:
        return []

    blocks = [
        _UnitBlock(
            start_pos=row_no,
            end_pos=row_no,
            text=text,
            word_count=_word_count(text),
            is_heading=is_heading,
        )
        for row_no, _sheet, text, is_heading in rows
    ]
    return _chunk_units(
        blocks,
        min_words=min_words,
        max_words=max_words,
        overlap_words=overlap_words,
    )


def read_xlsx_rows(path: str | Path, start_row: int, end_row: int) -> str:
    """Excel (.xlsx) dosyasının belirtilen 1-tabanlı mantıksal satır aralığını okur."""
    file_path = Path(path)
    rows = _iter_xlsx_logical_rows(file_path)
    selected = [item for item in rows if start_row <= item[0] <= end_row]
    if not selected:
        return f"{file_path}: belirtilen satır aralığında içerik yok."
    lines = [f"{row_no} [{sheet}]: {text}" for row_no, sheet, text, _ in selected]
    return f"{file_path} (satır {selected[0][0]}-{selected[-1][0]}):\n" + "\n".join(lines)


def _import_bs4() -> Any:
    try:
        from bs4 import BeautifulSoup
    except ImportError as exc:
        raise OptionalDependencyError(
            "HTML (.html/.htm) desteği için beautifulsoup4 gereklidir: `pip install beautifulsoup4`."
        ) from exc
    return BeautifulSoup


def _extract_html_blocks(path: Path) -> list[tuple[int, str, bool]]:
    BeautifulSoup = _import_bs4()
    raw_html = path.read_text(encoding="utf-8", errors="replace")
    soup = BeautifulSoup(raw_html, "html.parser")

    blocks: list[tuple[int, str, bool]] = []
    counter = 0

    title_tag = soup.find("title")
    if title_tag is not None:
        title_text = " ".join(title_tag.get_text(" ", strip=True).split())
        if title_text:
            counter += 1
            blocks.append((counter, f"# {title_text}", True))

    for tag in soup.find_all(list(_HTML_STRIP_TAGS)):
        tag.decompose()
    head_tag = soup.find("head")
    if head_tag is not None:
        head_tag.decompose()

    root = soup.body if soup.body is not None else soup
    seen_texts: set[str] = set()

    for elem in root.find_all(list(_HTML_BLOCK_TAGS)):
        # İç içe blok etiketlerinde yalnızca yaprak veya anlamlı bloğu al
        if elem.name != "tr" and elem.find(list(_HTML_BLOCK_TAGS)) is not None:
            continue

        if elem.name == "tr":
            cells = [
                " ".join(cell.get_text(" ", strip=True).split())
                for cell in elem.find_all(["th", "td"])
            ]
            text = " | ".join(c for c in cells if c)
            is_heading = False
        else:
            text = " ".join(elem.get_text(" ", strip=True).split())
            is_heading = elem.name in _HTML_HEADING_TAGS
            if is_heading and text:
                level = int(elem.name[1])
                text = f"{'#' * level} {text}"

        if not text:
            continue
        if is_heading and text in seen_texts and len(blocks) == 1:
            continue
        seen_texts.add(text)
        counter += 1
        blocks.append((counter, text, is_heading))

    # Yapısal etiket yoksa düz gövde metnine düş
    if not blocks:
        fallback = root.get_text("\n", strip=True)
        for line in fallback.splitlines():
            clean = " ".join(line.split())
            if clean:
                counter += 1
                blocks.append((counter, clean, False))

    return blocks


def extract_html(
    path: str | Path,
    *,
    min_words: int = 200,
    max_words: int = 400,
    overlap_words: int = 40,
) -> list[TextChunk]:
    """HTML dosyasından yalnızca anlamlı metin içeriğini çıkarıp parçalar."""
    file_path = Path(path)
    raw_blocks = _extract_html_blocks(file_path)
    if not raw_blocks:
        return []

    blocks = [
        _UnitBlock(
            start_pos=pos,
            end_pos=pos,
            text=text,
            word_count=_word_count(text),
            is_heading=is_heading,
        )
        for pos, text, is_heading in raw_blocks
    ]
    return _chunk_units(
        blocks,
        min_words=min_words,
        max_words=max_words,
        overlap_words=overlap_words,
    )


def read_html_blocks(path: str | Path, start_block: int, end_block: int) -> str:
    """HTML dosyasının belirtilen 1-tabanlı metin bloğu aralığını okur."""
    file_path = Path(path)
    raw_blocks = _extract_html_blocks(file_path)
    selected = [item for item in raw_blocks if start_block <= item[0] <= end_block]
    if not selected:
        return f"{file_path}: belirtilen aralıkta içerik yok."
    lines = [f"{pos}: {text}" for pos, text, _ in selected]
    return f"{file_path} (bölüm {selected[0][0]}-{selected[-1][0]}):\n" + "\n".join(lines)


def _import_pptx() -> Any:
    try:
        from pptx import Presentation
    except ImportError as exc:
        raise OptionalDependencyError(
            "PowerPoint (.pptx) desteği için python-pptx gereklidir: `pip install python-pptx`."
        ) from exc
    return Presentation


def _format_pptx_table(table: Any) -> str:
    rows: list[list[str]] = []
    for row in table.rows:
        cells = [_clean_cell(cell.text).replace("|", "\\|") for cell in row.cells]
        if any(cells):
            rows.append(cells)
    if not rows:
        return ""
    col_count = max(len(r) for r in rows)
    normalized = [r + [""] * (col_count - len(r)) for r in rows]
    header = "| " + " | ".join(normalized[0]) + " |"
    sep = "| " + " | ".join("---" for _ in range(col_count)) + " |"
    body = ["| " + " | ".join(r) + " |" for r in normalized[1:]]
    return "\n".join([header, sep, *body])


def _extract_slide_parts(slide: Any, slide_no: int) -> list[tuple[str, bool]]:
    parts: list[tuple[str, bool]] = []
    title_shape = getattr(slide.shapes, "title", None)
    title_text = ""
    if title_shape is not None and getattr(title_shape, "has_text_frame", False):
        title_text = " ".join(title_shape.text_frame.text.split())
    if title_text:
        parts.append((f"# Slayt {slide_no}: {title_text}", True))
    else:
        parts.append((f"# Slayt {slide_no}", True))

    for shape in slide.shapes:
        if title_shape is not None and shape == title_shape:
            continue
        if getattr(shape, "has_table", False):
            md_table = _format_pptx_table(shape.table)
            if md_table:
                parts.append((md_table, False))
            continue
        if getattr(shape, "has_text_frame", False):
            lines = [
                " ".join(p.text.split())
                for p in shape.text_frame.paragraphs
                if p.text.strip()
            ]
            if lines:
                parts.append(("\n".join(lines), False))

    if getattr(slide, "has_notes_slide", False):
        notes_frame = getattr(slide.notes_slide, "notes_text_frame", None)
        if notes_frame is not None:
            notes_text = " ".join(notes_frame.text.split())
            if notes_text:
                parts.append((f"Konuşmacı Notları: {notes_text}", False))

    # Yalnızca boş "# Slayt N" başlığı varsa içerik yok demektir
    if len(parts) == 1 and not title_text:
        return []
    return parts


def extract_pptx(
    path: str | Path,
    *,
    min_words: int = 200,
    max_words: int = 400,
    overlap_words: int = 40,
    max_slides_per_chunk: int = DEFAULT_MAX_SLIDES_PER_CHUNK,
) -> list[TextChunk]:
    """PowerPoint (.pptx) sunumunu slayt bazlı parçalar (başlık, metin, tablo ve notlar)."""
    Presentation = _import_pptx()
    file_path = Path(path)
    prs = Presentation(str(file_path))

    blocks: list[_UnitBlock] = []
    for slide_no, slide in enumerate(prs.slides, start=1):
        for text, is_heading in _extract_slide_parts(slide, slide_no):
            blocks.append(
                _UnitBlock(
                    start_pos=slide_no,
                    end_pos=slide_no,
                    text=text,
                    word_count=_word_count(text),
                    is_heading=is_heading,
                )
            )

    return _chunk_units(
        blocks,
        min_words=min_words,
        max_words=max_words,
        overlap_words=overlap_words,
        max_pos_span=max_slides_per_chunk,
    )


def read_pptx_slides(path: str | Path, start_slide: int, end_slide: int) -> str:
    """PowerPoint (.pptx) dosyasının belirtilen 1-tabanlı slayt aralığını okur."""
    Presentation = _import_pptx()
    file_path = Path(path)
    prs = Presentation(str(file_path))
    slides = list(prs.slides)
    selected = slides[start_slide - 1 : end_slide]
    if not selected:
        return f"{file_path}: belirtilen slayt aralığında içerik yok."

    out_parts: list[str] = []
    for offset, slide in enumerate(selected):
        slide_no = start_slide + offset
        extracted = _extract_slide_parts(slide, slide_no)
        body = "\n\n".join(text for text, _ in extracted) if extracted else "(Metin yok)"
        out_parts.append(f"--- Slayt {slide_no} ---\n{body}")
    last_slide = start_slide + len(selected) - 1
    return f"{file_path} (slayt {start_slide}-{last_slide}):\n" + "\n\n".join(out_parts)
