"""PDF ve Word (.docx) dosyalarını parçalar ve anlamlı gömülü görselleri çıkarır."""

from __future__ import annotations

from dataclasses import dataclass, field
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
DEFAULT_PDF_OCR_MIN_CHARS = 80
DEFAULT_PDF_VISION_MIN_DIM = 150


class OptionalDependencyError(ImportError):
    """İsteğe bağlı [pdf] bağımlılıkları eksik olduğunda fırlatılır."""


@dataclass(frozen=True)
class ExtractedImage:
    """Belgeden çıkarılıp önbelleğe kaydedilen gömülü görsel."""

    position: int
    image_path: str
    mime_type: str


@dataclass(frozen=True)
class PdfVisualImage:
    """PDF sayfasından Görsel Arama için çıkarılan JPEG görseli."""

    page_number: int
    image_path: str
    ocr_text: str | None = None


@dataclass(frozen=True)
class DocumentExtraction:
    """PDF veya DOCX dosyasından çıkarılan parçalar, gömülü görseller ve PDF görsel arama öğeleri."""

    chunks: list[TextChunk]
    images: list[ExtractedImage]
    pdf_visual_images: list[PdfVisualImage] = field(default_factory=list)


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


def _open_pdfium_document(file_path: Path) -> Any | None:
    """pypdfium2 kuruluysa PDF belgesini açar (Windows Unicode yolları için bayt yedekli)."""
    try:
        import pypdfium2 as pdfium
    except ImportError:
        return None
    try:
        return pdfium.PdfDocument(str(file_path))
    except Exception:
        try:
            return pdfium.PdfDocument(file_path.read_bytes())
        except Exception:
            return None


def _render_pdfium_page_pil(
    pdfium_doc: Any | None,
    page_index: int,
    *,
    scale: float = 2.0,
    max_side: int = 2048,
) -> Any | None:
    """Belirtilen 0-tabanlı PDF sayfasını PIL RGB görseline render eder."""
    if pdfium_doc is None:
        return None
    page = None
    bitmap = None
    try:
        page = pdfium_doc[page_index]
        bitmap = page.render(scale=scale)
        pil_img = bitmap.to_pil().convert("RGB")
        if max(pil_img.size) > max_side:
            from PIL import Image

            pil_img.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
        return pil_img
    except Exception:
        return None
    finally:
        if bitmap is not None:
            try:
                bitmap.close()
            except Exception:
                pass
        if page is not None:
            try:
                page.close()
            except Exception:
                pass


def _prepare_pdf_visual_jpeg(
    *,
    data: bytes | None = None,
    pil_image: Any | None = None,
    seen_hashes: set[str],
    min_dim: int = DEFAULT_PDF_VISION_MIN_DIM,
    min_bytes: int = DEFAULT_MIN_IMAGE_BYTES,
) -> tuple[Any, bytes] | None:
    """Anlamlı (>=150x150, tek renk olmayan, tekil) PDF görselini RGB PIL + JPEG baytına hazırlar."""
    img = pil_image
    if img is None and data:
        try:
            from PIL import Image

            img = Image.open(io.BytesIO(data))
        except Exception:
            img = None
    if img is None:
        return None

    width, height = img.size
    if width < min_dim or height < min_dim:
        return None
    if _is_solid_color_image(img):
        return None

    try:
        if img.mode in ("RGBA", "LA", "P"):
            from PIL import Image

            rgba = img.convert("RGBA")
            bg = Image.new("RGB", rgba.size, (255, 255, 255))
            bg.paste(rgba, mask=rgba.split()[-1])
            rgb = bg
        elif img.mode != "RGB":
            rgb = img.convert("RGB")
        else:
            rgb = img

        buf = io.BytesIO()
        rgb.save(buf, format="JPEG", quality=88, optimize=True)
        out_bytes = buf.getvalue()
    except Exception:
        return None

    if len(out_bytes) < min_bytes:
        return None

    digest = hashlib.sha256(out_bytes).hexdigest()
    if digest in seen_hashes:
        return None
    seen_hashes.add(digest)
    return rgb, out_bytes


def _save_pdf_visual_jpeg(
    *,
    data: bytes | None = None,
    pil_image: Any | None = None,
    target_dir: Path,
    filename: str,
    seen_hashes: set[str],
    min_dim: int = DEFAULT_PDF_VISION_MIN_DIM,
    min_bytes: int = DEFAULT_MIN_IMAGE_BYTES,
) -> Path | None:
    """Anlamlı (>=150x150, tek renk olmayan) PDF görselini JPEG olarak kaydeder."""
    prepared = _prepare_pdf_visual_jpeg(
        data=data,
        pil_image=pil_image,
        seen_hashes=seen_hashes,
        min_dim=min_dim,
        min_bytes=min_bytes,
    )
    if prepared is None:
        return None
    _, out_bytes = prepared
    target_dir.mkdir(parents=True, exist_ok=True)
    out_path = (target_dir / filename).resolve()
    out_path.write_bytes(out_bytes)
    return out_path


def _run_pil_ocr(ocr: Any, pil_img: Any, hint: str) -> str:
    if ocr is None or pil_img is None:
        return ""
    fn = getattr(ocr, "extract_text_from_pil", None)
    if callable(fn):
        try:
            return str(fn(pil_img, hint=hint) or "").strip()
        except Exception:
            return ""
    return ""


def extract_pdf(
    path: str | Path,
    *,
    image_cache_dir: Path | None = None,
    pdf_images_dir: Path | None = None,
    file_key: str | None = None,
    min_words: int = 200,
    max_words: int = 400,
    overlap_words: int = 40,
    max_pages_per_chunk: int = DEFAULT_MAX_PAGES_PER_CHUNK,
    min_image_dim: int = DEFAULT_MIN_IMAGE_DIM,
    min_image_bytes: int = DEFAULT_MIN_IMAGE_BYTES,
    ocr: Any | None = None,
    ocr_min_chars: int = DEFAULT_PDF_OCR_MIN_CHARS,
    vision_min_image_dim: int = DEFAULT_PDF_VISION_MIN_DIM,
) -> DocumentExtraction:
    """PDF dosyasını sayfa bazlı parçalar, düşük metinli sayfalarda OCR uygular ve görselleri çıkarır."""
    pypdf = _import_pypdf()
    file_path = Path(path)
    reader = pypdf.PdfReader(str(file_path))

    blocks: list[_UnitBlock] = []
    images: list[ExtractedImage] = []
    pdf_visual_images: list[PdfVisualImage] = []
    seen_hashes: set[str] = set()
    seen_visual_hashes: set[str] = set()

    subdir = _cache_subdir_name(file_path, file_key)
    target_dir = image_cache_dir / subdir if image_cache_dir is not None else None
    vision_dir = pdf_images_dir / subdir if pdf_images_dir is not None else None

    pdfium_doc: Any | None = None
    pdfium_attempted = False

    def _get_rendered_page(page_idx: int) -> Any | None:
        nonlocal pdfium_doc, pdfium_attempted
        if not pdfium_attempted:
            pdfium_attempted = True
            pdfium_doc = _open_pdfium_document(file_path)
        return _render_pdfium_page_pil(pdfium_doc, page_idx)

    try:
        for page_no, page in enumerate(reader.pages, start=1):
            page_images_count = 0
            page_visual_count = 0
            page_ocr_parts: list[str] = []
            page_images: list[Any] = []
            if target_dir is not None or vision_dir is not None or ocr is not None:
                try:
                    page_images = list(page.images)
                except Exception:
                    page_images = []

            if target_dir is not None:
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

            # Anlamlı gömülü görsellerde (>=150x150) OCR yalnızca 1 kez çalışır;
            # çıktı hem sayfa chunks (Sohbet RAG) hem de pdf_visual_images (Görsel Arama) için ortak kullanılır.
            if vision_dir is not None or ocr is not None:
                for img_file in page_images:
                    prepared_visual = _prepare_pdf_visual_jpeg(
                        data=getattr(img_file, "data", None),
                        pil_image=getattr(img_file, "image", None),
                        seen_hashes=seen_visual_hashes,
                        min_dim=vision_min_image_dim,
                        min_bytes=min_image_bytes,
                    )
                    if prepared_visual is None:
                        continue

                    rgb_pil, jpeg_bytes = prepared_visual
                    page_visual_count += 1
                    filename = f"page_{page_no}_img_{page_visual_count}.jpg"

                    saved_jpg: Path | None = None
                    if vision_dir is not None:
                        vision_dir.mkdir(parents=True, exist_ok=True)
                        saved_jpg = (vision_dir / filename).resolve()
                        saved_jpg.write_bytes(jpeg_bytes)

                    img_ocr_text: str | None = None
                    if ocr is not None:
                        img_ocr_text = _run_pil_ocr(
                            ocr,
                            rgb_pil,
                            hint=f"{file_path.name}:page_{page_no}|{filename}",
                        )
                        if img_ocr_text:
                            page_ocr_parts.append(img_ocr_text)

                    if saved_jpg is not None:
                        pdf_visual_images.append(
                            PdfVisualImage(
                                page_number=page_no,
                                image_path=str(saved_jpg),
                                ocr_text=img_ocr_text,
                            )
                        )

            raw_text = (page.extract_text() or "").strip()
            non_space_len = len("".join(raw_text.split()))
            is_low_text_page = non_space_len < ocr_min_chars

            # Gömülü görseli olmayan ama < 80 karakter metin içeren tam sayfa tarama/slayt yedeği
            if is_low_text_page and page_visual_count == 0 and (
                ocr is not None or vision_dir is not None
            ):
                rendered_pil = _get_rendered_page(page_no - 1)
                if rendered_pil is not None:
                    full_page_ocr: str | None = None
                    if ocr is not None:
                        full_page_ocr = _run_pil_ocr(
                            ocr,
                            rendered_pil,
                            hint=f"{file_path.name}:page_{page_no}|page_{page_no}_img_1.jpg",
                        )
                        if full_page_ocr:
                            page_ocr_parts.append(full_page_ocr)

                    if vision_dir is not None:
                        saved_page_jpg = _save_pdf_visual_jpeg(
                            pil_image=rendered_pil,
                            target_dir=vision_dir,
                            filename=f"page_{page_no}_img_1.jpg",
                            seen_hashes=seen_visual_hashes,
                            min_dim=vision_min_image_dim,
                            min_bytes=min_image_bytes,
                        )
                        if saved_page_jpg is not None:
                            page_visual_count += 1
                            pdf_visual_images.append(
                                PdfVisualImage(
                                    page_number=page_no,
                                    image_path=str(saved_page_jpg),
                                    ocr_text=full_page_ocr,
                                )
                            )

            combined_text = raw_text
            for ocr_part in page_ocr_parts:
                if not combined_text:
                    combined_text = ocr_part
                else:
                    norm_existing = " ".join(combined_text.lower().split())
                    norm_part = " ".join(ocr_part.lower().split())
                    if norm_part and norm_part not in norm_existing:
                        combined_text = f"{combined_text}\n\n{ocr_part}"

            if combined_text:
                paragraphs = [
                    p.strip() for p in combined_text.split("\n\n") if p.strip()
                ]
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
    finally:
        if pdfium_doc is not None:
            try:
                pdfium_doc.close()
            except Exception:
                pass

    chunks = _chunk_units(
        blocks,
        min_words=min_words,
        max_words=max_words,
        overlap_words=overlap_words,
        max_pos_span=max_pages_per_chunk,
    )
    return DocumentExtraction(
        chunks=chunks,
        images=images,
        pdf_visual_images=pdf_visual_images,
    )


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
