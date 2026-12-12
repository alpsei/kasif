"""PDF ve Word (.docx) dosyalarını parçalar ve anlamlı gömülü görselleri çıkarır."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import io
from pathlib import Path
from typing import Any

from kasif.chunkers.belge import TextChunk

_DRAWING_BLIP_TAG = "{http://schemas.openxmlformats.org/drawingml/2006/main}blip"
_REL_EMBED_ATTR = (
    "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}embed"
)
_VML_IMAGEDATA_TAG = "{urn:schemas-microsoft-com:vml}imagedata"
_REL_ID_ATTR = (
    "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"
)

DEFAULT_MIN_IMAGE_DIM = 100
DEFAULT_MIN_IMAGE_BYTES = 1024
DEFAULT_MAX_PAGES_PER_CHUNK = 2


class OptionalDependencyError(ImportError):
    """İsteğe bağlı [pdf] bağımlılıkları eksik olduğunda fırlatılır."""


@dataclass(frozen=True)
class ExtractedImage:
    """Belgeden çıkarılıp önbelleğe kaydedilen gömülü görsel."""

    position: int
    image_path: str
    mime_type: str


@dataclass(frozen=True)
class DocumentExtraction:
    """PDF veya DOCX dosyasından çıkarılan parçalar ve görseller."""

    chunks: list[TextChunk]
    images: list[ExtractedImage]


@dataclass(frozen=True)
class _UnitBlock:
    start_pos: int
    end_pos: int
    text: str
    word_count: int
    is_heading: bool


def _word_count(text: str) -> int:
    return len(text.split())


def _split_oversized_unit(
    block: _UnitBlock, max_words: int, overlap_words: int
) -> list[_UnitBlock]:
    if block.word_count <= max_words:
        return [block]

    words = block.text.split()
    step = max(1, max_words - overlap_words)
    pieces: list[_UnitBlock] = []
    for start in range(0, len(words), step):
        window = words[start : start + max_words]
        if not window:
            break
        pieces.append(
            _UnitBlock(
                start_pos=block.start_pos,
                end_pos=block.end_pos,
                text=" ".join(window),
                word_count=len(window),
                is_heading=False,
            )
        )
        if start + max_words >= len(words):
            break
    return pieces


def _select_overlap(blocks: list[_UnitBlock], overlap_words: int) -> list[_UnitBlock]:
    if overlap_words <= 0 or len(blocks) <= 1:
        return []

    selected: list[_UnitBlock] = []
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


def _make_chunk(blocks: list[_UnitBlock]) -> TextChunk:
    return TextChunk(
        start_line=blocks[0].start_pos,
        end_line=blocks[-1].end_pos,
        text="\n\n".join(b.text for b in blocks),
    )


def _chunk_units(
    raw_blocks: list[_UnitBlock],
    *,
    min_words: int = 200,
    max_words: int = 400,
    overlap_words: int = 40,
    max_pos_span: int | None = None,
) -> list[TextChunk]:
    if min_words <= 0 or max_words < min_words:
        raise ValueError("min_words pozitif olmalı ve max_words >= min_words olmalıdır.")
    if overlap_words < 0 or overlap_words >= max_words:
        raise ValueError("overlap_words 0 ile max_words arasında olmalıdır.")

    blocks: list[_UnitBlock] = []
    for block in raw_blocks:
        blocks.extend(_split_oversized_unit(block, max_words, overlap_words))

    chunks: list[TextChunk] = []
    current: list[_UnitBlock] = []
    current_words = 0

    for block in blocks:
        should_split_heading = (
            block.is_heading and current and current_words >= min_words
        )
        should_split_size = current and (current_words + block.word_count > max_words)
        should_split_span = (
            max_pos_span is not None
            and current
            and (block.end_pos - current[0].start_pos + 1) > max_pos_span
        )

        if should_split_heading or should_split_size or should_split_span:
            chunks.append(_make_chunk(current))
            overlap = (
                []
                if (block.is_heading or should_split_span)
                else _select_overlap(current, overlap_words)
            )
            if (
                overlap
                and sum(b.word_count for b in overlap) + block.word_count <= max_words
                and (
                    max_pos_span is None
                    or (block.end_pos - overlap[0].start_pos + 1) <= max_pos_span
                )
            ):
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


def _cache_subdir_name(path: Path, file_key: str | None) -> str:
    if file_key:
        return file_key[:16]
    return hashlib.sha256(str(path.resolve()).encode("utf-8")).hexdigest()[:16]


def _is_solid_color_image(pil_img: Any) -> bool:
    try:
        extrema = pil_img.convert("RGB").getextrema()
        return all(lo == hi for lo, hi in extrema)
    except Exception:
        return False


def _prepare_filtered_image(
    data: bytes | None,
    *,
    pil_image: Any | None = None,
    min_image_dim: int = DEFAULT_MIN_IMAGE_DIM,
    min_image_bytes: int = DEFAULT_MIN_IMAGE_BYTES,
) -> tuple[bytes, str, str] | None:
    """Küçük, tek renkli veya anlamsız görselleri eler; geçerliyse (bytes, ext, mime) döndürür."""
    img = pil_image
    if img is None and data:
        try:
            from PIL import Image

            img = Image.open(io.BytesIO(data))
        except Exception:
            img = None

    if img is not None:
        width, height = img.size
        if width < min_image_dim or height < min_image_dim:
            return None
        if _is_solid_color_image(img):
            return None

    out_bytes: bytes | None = None
    ext = ".png"
    mime_type = "image/png"

    if data:
        if data.startswith(b"\x89PNG\r\n\x1a\n"):
            out_bytes, ext, mime_type = data, ".png", "image/png"
        elif data.startswith(b"\xff\xd8\xff"):
            out_bytes, ext, mime_type = data, ".jpg", "image/jpeg"

    if out_bytes is None:
        if img is None:
            return None
        buf = io.BytesIO()
        try:
            converted = img if img.mode in ("RGB", "RGBA", "L") else img.convert("RGB")
            converted.save(buf, format="PNG")
            out_bytes = buf.getvalue()
        except Exception:
            return None

    if len(out_bytes) < min_image_bytes:
        return None

    return out_bytes, ext, mime_type


def _save_filtered_unique_image(
    data: bytes | None,
    target_dir: Path,
    stem: str,
    *,
    seen_hashes: set[str],
    pil_image: Any | None = None,
    min_image_dim: int = DEFAULT_MIN_IMAGE_DIM,
    min_image_bytes: int = DEFAULT_MIN_IMAGE_BYTES,
) -> tuple[Path, str] | None:
    prepared = _prepare_filtered_image(
        data,
        pil_image=pil_image,
        min_image_dim=min_image_dim,
        min_image_bytes=min_image_bytes,
    )
    if prepared is None:
        return None

    out_bytes, ext, mime_type = prepared
    digest = hashlib.sha256(out_bytes).hexdigest()
    if digest in seen_hashes:
        return None

    seen_hashes.add(digest)
    target_dir.mkdir(parents=True, exist_ok=True)
    out_path = (target_dir / f"{stem}{ext}").resolve()
    out_path.write_bytes(out_bytes)
    return out_path, mime_type


def _import_pypdf() -> Any:
    try:
        import pypdf
    except ImportError as exc:
        raise OptionalDependencyError(
            "PDF desteği için [pdf] bağımlılıklarını kurun: `pip install kasif[pdf]` (pypdf eksik)."
        ) from exc
    return pypdf


def _import_docx() -> Any:
    try:
        import docx
    except ImportError as exc:
        raise OptionalDependencyError(
            "Word (.docx) desteği için [pdf] bağımlılıklarını kurun: "
            "`pip install kasif[pdf]` (python-docx eksik)."
        ) from exc
    return docx


def extract_pdf(
    path: str | Path,
    *,
    image_cache_dir: Path | None = None,
    file_key: str | None = None,
    min_words: int = 200,
    max_words: int = 400,
    overlap_words: int = 40,
    max_pages_per_chunk: int = DEFAULT_MAX_PAGES_PER_CHUNK,
    min_image_dim: int = DEFAULT_MIN_IMAGE_DIM,
    min_image_bytes: int = DEFAULT_MIN_IMAGE_BYTES,
) -> DocumentExtraction:
    """PDF dosyasını sayfa bazlı parçalar, küçük/tekrar eden görselleri eleyerek çıkarır."""
    pypdf = _import_pypdf()
    file_path = Path(path)
    reader = pypdf.PdfReader(str(file_path))

    blocks: list[_UnitBlock] = []
    images: list[ExtractedImage] = []
    seen_hashes: set[str] = set()
    target_dir = (
        image_cache_dir / _cache_subdir_name(file_path, file_key)
        if image_cache_dir is not None
        else None
    )

    for page_no, page in enumerate(reader.pages, start=1):
        page_images_count = 0
        if target_dir is not None:
            try:
                page_images = list(page.images)
            except Exception:
                page_images = []
            for img_idx, img_file in enumerate(page_images, start=1):
                saved = _save_filtered_unique_image(
                    getattr(img_file, "data", None),
                    target_dir,
                    f"sayfa_{page_no}_gorsel_{img_idx}",
                    seen_hashes=seen_hashes,
                    pil_image=getattr(img_file, "image", None),
                    min_image_dim=min_image_dim,
                    min_image_bytes=min_image_bytes,
                )
                if saved is not None:
                    saved_path, mime_type = saved
                    images.append(
                        ExtractedImage(
                            position=page_no,
                            image_path=str(saved_path),
                            mime_type=mime_type,
                        )
                    )
                    page_images_count += 1

        raw_text = (page.extract_text() or "").strip()
        if raw_text:
            paragraphs = [p.strip() for p in raw_text.split("\n\n") if p.strip()]
            for para in paragraphs:
                blocks.append(
                    _UnitBlock(
                        start_pos=page_no,
                        end_pos=page_no,
                        text=para,
                        word_count=_word_count(para),
                        is_heading=False,
                    )
                )
        elif page_images_count > 0:
            placeholder = f"[Sayfa {page_no}: {page_images_count} gömülü görsel]"
            blocks.append(
                _UnitBlock(
                    start_pos=page_no,
                    end_pos=page_no,
                    text=placeholder,
                    word_count=_word_count(placeholder),
                    is_heading=False,
                )
            )

    chunks = _chunk_units(
        blocks,
        min_words=min_words,
        max_words=max_words,
        overlap_words=overlap_words,
        max_pos_span=max_pages_per_chunk,
    )
    return DocumentExtraction(chunks=chunks, images=images)


def _extract_xml_image_rids(element: Any) -> list[str]:
    rids: list[str] = []
    for elem in element.iter():
        if elem.tag == _DRAWING_BLIP_TAG:
            rid = elem.get(_REL_EMBED_ATTR)
            if rid:
                rids.append(rid)
        elif elem.tag == _VML_IMAGEDATA_TAG:
            rid = elem.get(_REL_ID_ATTR)
            if rid:
                rids.append(rid)
    return rids


def _format_docx_table_markdown(table: Any) -> str:
    rows: list[list[str]] = []
    for row in table.rows:
        cells = [" ".join(cell.text.split()).replace("|", "\\|") for cell in row.cells]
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


def _iter_docx_body_items(document: Any) -> list[Any]:
    if hasattr(document, "iter_inner_content"):
        return list(document.iter_inner_content())
    return list(document.paragraphs)


def extract_docx(
    path: str | Path,
    *,
    image_cache_dir: Path | None = None,
    file_key: str | None = None,
    min_words: int = 200,
    max_words: int = 400,
    overlap_words: int = 40,
    min_image_dim: int = DEFAULT_MIN_IMAGE_DIM,
    min_image_bytes: int = DEFAULT_MIN_IMAGE_BYTES,
) -> DocumentExtraction:
    """Word (.docx) dosyasını paragraf, başlık ve tablo sırasıyla parçalar ve görselleri çıkarır."""
    docx = _import_docx()
    from docx.table import Table

    file_path = Path(path)
    document = docx.Document(str(file_path))

    blocks: list[_UnitBlock] = []
    images: list[ExtractedImage] = []
    seen_hashes: set[str] = set()
    target_dir = (
        image_cache_dir / _cache_subdir_name(file_path, file_key)
        if image_cache_dir is not None
        else None
    )
    related_parts = document.part.related_parts

    for item_no, item in enumerate(_iter_docx_body_items(document), start=1):
        item_images_count = 0
        if target_dir is not None:
            rids = _extract_xml_image_rids(item._element)
            for img_idx, rid in enumerate(rids, start=1):
                part = related_parts.get(rid)
                if part is None:
                    continue
                saved = _save_filtered_unique_image(
                    getattr(part, "blob", None),
                    target_dir,
                    f"oge_{item_no}_gorsel_{img_idx}",
                    seen_hashes=seen_hashes,
                    min_image_dim=min_image_dim,
                    min_image_bytes=min_image_bytes,
                )
                if saved is not None:
                    saved_path, mime_type = saved
                    images.append(
                        ExtractedImage(
                            position=item_no,
                            image_path=str(saved_path),
                            mime_type=mime_type,
                        )
                    )
                    item_images_count += 1

        if isinstance(item, Table):
            md_table = _format_docx_table_markdown(item)
            if md_table:
                blocks.append(
                    _UnitBlock(
                        start_pos=item_no,
                        end_pos=item_no,
                        text=md_table,
                        word_count=_word_count(md_table),
                        is_heading=False,
                    )
                )
            elif item_images_count > 0:
                placeholder = f"[Tablo {item_no}: {item_images_count} gömülü görsel]"
                blocks.append(
                    _UnitBlock(
                        start_pos=item_no,
                        end_pos=item_no,
                        text=placeholder,
                        word_count=_word_count(placeholder),
                        is_heading=False,
                    )
                )
            continue

        text = item.text.strip()
        style_name = (getattr(item.style, "name", None) or "").lower()
        is_heading = style_name.startswith("heading") or "başlık" in style_name

        if text:
            blocks.append(
                _UnitBlock(
                    start_pos=item_no,
                    end_pos=item_no,
                    text=text,
                    word_count=_word_count(text),
                    is_heading=is_heading,
                )
            )
        elif item_images_count > 0:
            placeholder = f"[Paragraf {item_no}: {item_images_count} gömülü görsel]"
            blocks.append(
                _UnitBlock(
                    start_pos=item_no,
                    end_pos=item_no,
                    text=placeholder,
                    word_count=_word_count(placeholder),
                    is_heading=False,
                )
            )

    chunks = _chunk_units(
        blocks,
        min_words=min_words,
        max_words=max_words,
        overlap_words=overlap_words,
    )
    return DocumentExtraction(chunks=chunks, images=images)


def read_pdf_pages(path: str | Path, start_page: int, end_page: int) -> str:
    """PDF dosyasının belirtilen 1-tabanlı sayfa aralığındaki metni döndürür."""
    pypdf = _import_pypdf()
    file_path = Path(path)
    reader = pypdf.PdfReader(str(file_path))
    selected = reader.pages[start_page - 1 : end_page]
    if not selected:
        return f"{file_path}: belirtilen sayfa aralığında içerik yok."

    parts: list[str] = []
    for offset, page in enumerate(selected):
        page_no = start_page + offset
        content = (page.extract_text() or "").strip() or "(Metin yok)"
        parts.append(f"--- Sayfa {page_no} ---\n{content}")
    last_page = start_page + len(selected) - 1
    return f"{file_path} (sayfa {start_page}-{last_page}):\n" + "\n\n".join(parts)


def read_docx_paragraphs(path: str | Path, start_para: int, end_para: int) -> str:
    """Word (.docx) dosyasının belirtilen 1-tabanlı paragraf/tablo aralığını döndürür."""
    docx = _import_docx()
    from docx.table import Table

    file_path = Path(path)
    document = docx.Document(str(file_path))
    items = _iter_docx_body_items(document)
    selected = items[start_para - 1 : end_para]
    if not selected:
        return f"{file_path}: belirtilen paragraf aralığında içerik yok."

    parts: list[str] = []
    for offset, item in enumerate(selected):
        item_no = start_para + offset
        if isinstance(item, Table):
            md_table = _format_docx_table_markdown(item) or "(Boş tablo)"
            parts.append(f"{item_no}:\n{md_table}")
        else:
            parts.append(f"{item_no}: {item.text}")
    last_item = start_para + len(selected) - 1
    return f"{file_path} (paragraf {start_para}-{last_item}):\n" + "\n".join(parts)
