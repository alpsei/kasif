"""Klasör tarama, artımlı indeksleme, silineni temizleme ve arama akışı."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path
import re
from typing import Callable, Sequence
import warnings

import numpy as np

from kasif.chunkers.belge import TextChunk, chunk_document
from kasif.chunkers.extra_docs import (
    extract_csv,
    extract_html,
    extract_pptx,
    extract_xlsx,
)
from kasif.chunkers.kod import CODE_EXTENSIONS, chunk_code
from kasif.chunkers.pdf_docx import (
    ExtractedImage,
    OptionalDependencyError,
    PdfVisualImage,
    extract_docx,
    extract_pdf,
)
from kasif.embed import Embedder
from kasif.ocr import ImageOCR, get_default_ocr
from kasif.store import ImageSearchResult, IndexStore, SearchResult
from kasif.vision import VisionEmbedder

DOCUMENT_EXTENSIONS = frozenset(
    {".md", ".txt", ".pdf", ".docx", ".xlsx", ".csv", ".html", ".htm", ".pptx"}
)
IMAGE_EXTENSIONS = frozenset({".png", ".jpg", ".jpeg", ".webp"})
SUPPORTED_EXTENSIONS = DOCUMENT_EXTENSIONS | CODE_EXTENSIONS
IGNORED_DIRS = frozenset(
    {
        ".git",
        ".venv",
        "venv",
        "node_modules",
        "__pycache__",
        "build",
        "dist",
        ".kasif_images",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        ".tox",
    }
)


@dataclass(frozen=True)
class IndexStats:
    """Bir indeksleme çalışmasının özeti."""

    added: int = 0
    updated: int = 0
    unchanged: int = 0
    deleted: int = 0
    chunks_indexed: int = 0
    images_extracted: int = 0
    skipped: int = 0
    warnings: tuple[str, ...] = ()
    images_indexed: int = 0
    images_unchanged: int = 0
    images_deleted: int = 0
    images_ocr_updated: int = 0


@dataclass(frozen=True)
class ImageIndexStats:
    """Görsel embedding ve OCR indeksleme çalışmasının özeti."""

    indexed: int = 0
    unchanged: int = 0
    deleted: int = 0
    skipped: int = 0
    ocr_updated: int = 0
    warnings: tuple[str, ...] = ()


def compute_file_hash(path: Path) -> str:
    """Dosyanın SHA-256 özetini hesaplar."""
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(65536), b""):
            hasher.update(block)
    return hasher.hexdigest()


def scan_folder(
    folder: Path,
    *,
    extensions: frozenset[str] = SUPPORTED_EXTENSIONS,
) -> list[Path]:
    """Klasördeki veya tekil dosya yolundaki desteklenen belge/kod dosyalarını döndürür."""
    root = folder.resolve()
    if not root.exists():
        raise FileNotFoundError(f"Yol bulunamadı: {root}")

    if root.is_file():
        if root.suffix.lower() in extensions:
            return [root]
        return []

    if not root.is_dir():
        raise NotADirectoryError(f"Belirtilen yol klasör veya dosya değil: {root}")

    found: list[Path] = []
    for path in root.rglob("*"):
        if not path.is_file():
            continue
        rel_parts = path.relative_to(root).parts[:-1]
        if any(part in IGNORED_DIRS for part in rel_parts):
            continue
        if path.suffix.lower() in extensions:
            found.append(path.resolve())

    found.sort()
    return found


_PDF_PAGE_IMG_RE = re.compile(r"^page_(\d+)_img_\d+\.jpe?g$", re.IGNORECASE)


def _extract_file(
    path: Path,
    *,
    root: Path,
    file_hash: str,
    image_cache_dir: Path | None,
    pdf_images_dir: Path | None,
    min_words: int,
    max_words: int,
    overlap_words: int,
    ocr: ImageOCR | None = None,
) -> tuple[str, list[TextChunk], list[ExtractedImage], list[PdfVisualImage]]:
    suffix = path.suffix.lower()
    if suffix in CODE_EXTENSIONS:
        rel_display = (
            path.name if root.is_file() else path.relative_to(root).as_posix()
        )
        chunks = chunk_code(
            path,
            max_words=max_words,
            display_path=rel_display,
        )
        return "kod", chunks, [], []

    if suffix == ".pdf":
        extracted = extract_pdf(
            path,
            image_cache_dir=image_cache_dir,
            pdf_images_dir=pdf_images_dir,
            file_key=file_hash,
            min_words=min_words,
            max_words=max_words,
            overlap_words=overlap_words,
            ocr=ocr,
        )
        return "belge", extracted.chunks, extracted.images, extracted.pdf_visual_images

    if suffix == ".docx":
        extracted = extract_docx(
            path,
            image_cache_dir=image_cache_dir,
            file_key=file_hash,
            min_words=min_words,
            max_words=max_words,
            overlap_words=overlap_words,
        )
        return "belge", extracted.chunks, extracted.images, []

    if suffix == ".csv":
        chunks = extract_csv(
            path,
            min_words=min_words,
            max_words=max_words,
            overlap_words=overlap_words,
        )
        return "belge", chunks, [], []

    if suffix == ".xlsx":
        chunks = extract_xlsx(
            path,
            min_words=min_words,
            max_words=max_words,
            overlap_words=overlap_words,
        )
        return "belge", chunks, [], []

    if suffix in (".html", ".htm"):
        chunks = extract_html(
            path,
            min_words=min_words,
            max_words=max_words,
            overlap_words=overlap_words,
        )
        return "belge", chunks, [], []

    if suffix == ".pptx":
        chunks = extract_pptx(
            path,
            min_words=min_words,
            max_words=max_words,
            overlap_words=overlap_words,
        )
        return "belge", chunks, [], []

    chunks = chunk_document(
        path,
        min_words=min_words,
        max_words=max_words,
        overlap_words=overlap_words,
    )
    return "belge", chunks, [], []


def index_folder(
    folder: str | Path,
    store: IndexStore,
    embedder: Embedder,
    *,
    min_words: int = 200,
    max_words: int = 400,
    overlap_words: int = 40,
    progress_callback: Callable[[int, int, str], None] | None = None,
    ocr: ImageOCR | None = None,
    extract_pdf_visuals: bool = False,
    _collected_pdf_visuals: list[tuple[str, int, Path, str | None]] | None = None,
) -> IndexStats:
    """Klasördeki yeni/değişen belge ve kod dosyalarını indeksler, silinenleri temizler."""
    root = Path(folder).resolve()
    current_paths = {str(p): p for p in scan_folder(root)}
    existing_files = store.get_files()
    active_ocr = ocr if ocr is not None else get_default_ocr()

    added = 0
    updated = 0
    unchanged = 0
    deleted = 0
    chunks_indexed = 0
    images_extracted = 0
    skipped = 0
    warning_messages: list[str] = []

    if root.is_dir():
        for existing_path in existing_files:
            if existing_path in current_paths:
                continue
            try:
                in_root = Path(existing_path).resolve().is_relative_to(root)
            except ValueError:
                in_root = False
            if in_root and store.delete_file(existing_path):
                deleted += 1

    total_files = len(current_paths)
    for file_idx, (path_str, path) in enumerate(current_paths.items(), start=1):
        if progress_callback is not None:
            progress_callback(file_idx, total_files, path.name)
        file_hash = compute_file_hash(path)
        existing = existing_files.get(path_str)
        if existing is not None and existing.hash == file_hash:
            unchanged += 1
            # Değişmeyen PDF'in görsel önbelleği varsa Görsel Arama için topla
            if (
                extract_pdf_visuals
                and _collected_pdf_visuals is not None
                and path.suffix.lower() == ".pdf"
                and store.pdf_images_dir is not None
            ):
                pdf_subdir = store.pdf_images_dir / file_hash[:16]
                if pdf_subdir.exists():
                    for img_file in sorted(pdf_subdir.glob("page_*_img_*.jpg")):
                        match = _PDF_PAGE_IMG_RE.match(img_file.name)
                        if match:
                            _collected_pdf_visuals.append(
                                (path_str, int(match.group(1)), img_file.resolve(), None)
                            )
                else:
                    # Daha önce görsel arama kapalıyken indekslenmiş PDF'ten görselleri çıkar
                    try:
                        extracted = extract_pdf(
                            path,
                            image_cache_dir=None,
                            pdf_images_dir=store.pdf_images_dir,
                            file_key=file_hash,
                            min_words=min_words,
                            max_words=max_words,
                            overlap_words=overlap_words,
                            ocr=None,
                        )
                        for vis in extracted.pdf_visual_images:
                            _collected_pdf_visuals.append(
                                (path_str, vis.page_number, Path(vis.image_path).resolve(), vis.ocr_text)
                            )
                    except Exception:
                        pass
            continue

        try:
            tur, chunks, images, pdf_visuals = _extract_file(
                path,
                root=root,
                file_hash=file_hash,
                image_cache_dir=store.image_cache_dir,
                pdf_images_dir=store.pdf_images_dir if extract_pdf_visuals else None,
                min_words=min_words,
                max_words=max_words,
                overlap_words=overlap_words,
                ocr=active_ocr,
            )
        except OptionalDependencyError as exc:
            skipped += 1
            msg = f"{path.name} atlandı: {exc}"
            warnings.warn(msg, UserWarning, stacklevel=2)
            warning_messages.append(msg)
            continue

        if chunks:
            vectors = embedder.encode_document([chunk.text for chunk in chunks])
        else:
            vectors = np.empty((0, embedder.dim), dtype=np.float32)

        store.upsert_file(
            path=path_str,
            file_hash=file_hash,
            mtime=path.stat().st_mtime,
            tur=tur,
            chunks=chunks,
            vectors=vectors,
            images=images,
        )

        # Güncellenen PDF'in eski pdf_images kayıtlarını temizle, yenilerini topla
        if path.suffix.lower() == ".pdf" and extract_pdf_visuals:
            keep_visual_paths = {str(Path(v.image_path).resolve()) for v in pdf_visuals}
            store.delete_image_embeddings_for_pdf(path_str, keep_paths=keep_visual_paths)
            if _collected_pdf_visuals is not None:
                for vis in pdf_visuals:
                    _collected_pdf_visuals.append(
                        (path_str, vis.page_number, Path(vis.image_path).resolve(), vis.ocr_text)
                    )

        chunks_indexed += len(chunks)
        images_extracted += len(images)
        if existing is None:
            added += 1
        else:
            updated += 1

    return IndexStats(
        added=added,
        updated=updated,
        unchanged=unchanged,
        deleted=deleted,
        chunks_indexed=chunks_indexed,
        images_extracted=images_extracted,
        skipped=skipped,
        warnings=tuple(warning_messages),
    )


def _is_covered_by_targets(file_path: Path, targets: Sequence[Path]) -> bool:
    resolved_file = file_path.resolve()
    for target in targets:
        resolved_target = target.resolve()
        if resolved_target == resolved_file:
            return True
        if resolved_target.is_dir():
            try:
                if resolved_file.is_relative_to(resolved_target):
                    return True
            except ValueError:
                continue
    return False


def scan_image_folder(
    folder: Path,
    *,
    extensions: frozenset[str] = IMAGE_EXTENSIONS,
) -> list[Path]:
    """Klasördeki veya tekil dosya yolundaki desteklenen görsel dosyalarını döndürür."""
    return scan_folder(folder, extensions=extensions)


def _read_image_dimensions(path: Path) -> tuple[int, int]:
    from PIL import Image, ImageOps

    with Image.open(path) as img:
        transposed = ImageOps.exif_transpose(img)
        return int(transposed.width), int(transposed.height)


def sync_images(
    targets: Sequence[str | Path],
    store: IndexStore,
    vision_embedder: VisionEmbedder,
    *,
    ocr: ImageOCR | None = None,
    progress_callback: Callable[[int, int, str], None] | None = None,
    pdf_visual_images: Sequence[tuple[str, int, Path, str | None]] = (),
) -> ImageIndexStats:
    """Kaynak klasör/dosyalardaki ve PDF'lerden çıkarılan görselleri artımlı indeksler."""
    resolved_targets = [Path(t).expanduser().resolve() for t in targets]
    existing_targets = [t for t in resolved_targets if t.exists()]

    # path_str -> (path, source_pdf, page_number, precomputed_ocr)
    current_images: dict[str, tuple[Path, str | None, int | None, str | None]] = {}
    for target in existing_targets:
        for img_path in scan_image_folder(target):
            current_images[str(img_path)] = (img_path, None, None, None)

    for source_pdf, page_number, img_path, pre_ocr in pdf_visual_images:
        resolved_img = img_path.resolve()
        if resolved_img.exists() and resolved_img.is_file():
            current_images[str(resolved_img)] = (
                resolved_img,
                source_pdf,
                page_number,
                pre_ocr,
            )

    existing_records = store.get_image_embeddings()
    deleted = 0
    for existing_path in list(existing_records.keys()):
        if existing_path not in current_images:
            if store.delete_image_embedding(existing_path):
                deleted += 1

    unchanged = 0
    skipped = 0
    warning_messages: list[str] = []
    pending: list[
        tuple[str, Path, float, int, int, int, str | None, int | None, str | None]
    ] = []
    ocr_backfill: list[tuple[str, Path, str | None]] = []

    for path_str, (path, source_pdf, page_number, pre_ocr) in current_images.items():
        try:
            st = path.stat()
        except OSError as exc:
            skipped += 1
            warning_messages.append(f"{path.name} okunamadı: {exc}")
            continue

        mtime = float(st.st_mtime)
        size = int(st.st_size)
        existing = existing_records.get(path_str)
        if (
            existing is not None
            and existing.size == size
            and abs(existing.mtime - mtime) < 1e-6
            and existing.source_pdf == source_pdf
            and existing.page_number == page_number
        ):
            if existing.ocr_text is None:
                ocr_backfill.append((path_str, path, pre_ocr))
            else:
                unchanged += 1
            continue

        try:
            width, height = _read_image_dimensions(path)
        except Exception as exc:
            skipped += 1
            warning_messages.append(f"{path.name} görsel boyutu okunamadı: {exc}")
            continue

        pending.append(
            (path_str, path, mtime, size, width, height, source_pdf, page_number, pre_ocr)
        )

    active_ocr: ImageOCR | None = None
    if pending or ocr_backfill:
        active_ocr = ocr if ocr is not None else get_default_ocr()

    total_work = len(pending) + len(ocr_backfill)
    done_work = 0

    indexed = 0
    if pending:
        if progress_callback is not None:
            progress_callback(0, max(total_work, 1), f"Görseller vektörleniyor ({len(pending)} adet)…")
        vectors = vision_embedder.encode_images([item[1] for item in pending])
        if len(vectors) != len(pending):
            raise ValueError("Görsel sayısı ile üretilen vektör sayısı eşleşmiyor.")

        for idx, (
            path_str,
            path,
            mtime,
            size,
            width,
            height,
            source_pdf,
            page_number,
            pre_ocr,
        ) in enumerate(pending, start=1):
            if pre_ocr is not None:
                ocr_text = pre_ocr
            else:
                ocr_text = active_ocr.extract_text(path) if active_ocr is not None else ""
            store.upsert_image_embedding(
                path=path_str,
                mtime=mtime,
                size=size,
                embedding=vectors[idx - 1],
                width=width,
                height=height,
                ocr_text=ocr_text,
                source_pdf=source_pdf,
                page_number=page_number,
            )
            indexed += 1
            done_work += 1
            if progress_callback is not None:
                progress_callback(done_work, max(total_work, 1), path.name)

    ocr_updated = 0
    if ocr_backfill and active_ocr is not None:
        for path_str, path, pre_ocr in ocr_backfill:
            ocr_text = pre_ocr if pre_ocr is not None else active_ocr.extract_text(path)
            if store.update_image_ocr(path_str, ocr_text):
                ocr_updated += 1
            done_work += 1
            if progress_callback is not None:
                progress_callback(done_work, max(total_work, 1), f"OCR: {path.name}")

    return ImageIndexStats(
        indexed=indexed,
        unchanged=unchanged,
        deleted=deleted,
        skipped=skipped,
        ocr_updated=ocr_updated,
        warnings=tuple(warning_messages),
    )


def sync_targets(
    targets: Sequence[str | Path],
    store: IndexStore,
    embedder: Embedder,
    *,
    min_words: int = 200,
    max_words: int = 400,
    overlap_words: int = 40,
    progress_callback: Callable[[int, int, str], None] | None = None,
    vision_embedder: VisionEmbedder | None = None,
    ocr: ImageOCR | None = None,
) -> IndexStats:
    """Tüm yapılandırılmış klasör/dosya yollarını indeksler ve çıkarılan yolları temizler."""
    resolved_targets = [Path(t).expanduser().resolve() for t in targets]
    existing_targets = [t for t in resolved_targets if t.exists()]

    added = 0
    updated = 0
    unchanged = 0
    deleted = 0
    chunks_indexed = 0
    images_extracted = 0
    skipped = 0
    warnings_all: list[str] = []

    for missing_target in resolved_targets:
        if not missing_target.exists():
            msg = f"Yol bulunamadı ve atlandı: {missing_target}"
            warnings.warn(msg, UserWarning, stacklevel=2)
            warnings_all.append(msg)
            skipped += 1

    # Artık yapılandırılmış hiçbir klasör/dosya kapsamında olmayan eski kayıtları temizle
    for existing_path in list(store.get_files().keys()):
        if not _is_covered_by_targets(Path(existing_path), existing_targets):
            if store.delete_file(existing_path):
                deleted += 1

    # Toplam dosya sayısını önceden hesaplayarak gerçekçi ilerleme bildirimi sağla
    total_all = 0
    if progress_callback is not None:
        for target in existing_targets:
            total_all += len(scan_folder(target))

    processed_so_far = 0
    collected_pdf_visuals: list[tuple[str, int, Path, str | None]] = []
    for target in existing_targets:
        target_count = len(scan_folder(target)) if progress_callback is not None else 0

        def _forward_progress(
            current: int, _target_total: int, filename: str, offset: int = processed_so_far
        ) -> None:
            if progress_callback is not None:
                progress_callback(offset + current, max(total_all, 1), filename)

        stats = index_folder(
            target,
            store,
            embedder,
            min_words=min_words,
            max_words=max_words,
            overlap_words=overlap_words,
            progress_callback=_forward_progress if progress_callback is not None else None,
            ocr=ocr,
            extract_pdf_visuals=vision_embedder is not None,
            _collected_pdf_visuals=collected_pdf_visuals if vision_embedder is not None else None,
        )
        processed_so_far += target_count
        added += stats.added
        updated += stats.updated
        unchanged += stats.unchanged
        deleted += stats.deleted
        chunks_indexed += stats.chunks_indexed
        images_extracted += stats.images_extracted
        skipped += stats.skipped
        warnings_all.extend(stats.warnings)

    store.prune_orphan_images()

    images_indexed = 0
    images_unchanged = 0
    images_deleted = 0
    images_ocr_updated = 0
    if vision_embedder is not None:
        img_stats = sync_images(
            existing_targets,
            store,
            vision_embedder,
            ocr=ocr,
            progress_callback=progress_callback,
            pdf_visual_images=collected_pdf_visuals,
        )
        images_indexed = img_stats.indexed
        images_unchanged = img_stats.unchanged
        images_deleted = img_stats.deleted
        images_ocr_updated = img_stats.ocr_updated
        skipped += img_stats.skipped
        warnings_all.extend(img_stats.warnings)
        store.prune_orphan_pdf_images()

    return IndexStats(
        added=added,
        updated=updated,
        unchanged=unchanged,
        deleted=deleted,
        chunks_indexed=chunks_indexed,
        images_extracted=images_extracted,
        skipped=skipped,
        warnings=tuple(warnings_all),
        images_indexed=images_indexed,
        images_unchanged=images_unchanged,
        images_deleted=images_deleted,
        images_ocr_updated=images_ocr_updated,
    )


def ara(
    sorgu: str,
    store: IndexStore,
    embedder: Embedder,
    *,
    tur: str = "hepsi",
    k: int = 5,
) -> list[SearchResult]:
    """Sorguyu vektörleştirir ve depodaki en alakalı k parçayı döndürür."""
    if not sorgu.strip():
        return []
    query_vec = embedder.encode_query([sorgu])[0]
    return store.search(query_vec, tur=tur, k=k)


def search_images(
    sorgu: str,
    store: IndexStore,
    text_embedder: Embedder,
    vision_embedder: VisionEmbedder,
    *,
    k: int = 12,
) -> list[ImageSearchResult]:
    """Türkçe sorguyu Gözcü-Bilge v2 + RapidOCR FTS5 hibrit aramasıyla görsellerde arar."""
    if not sorgu.strip():
        return []
    query_vec = vision_embedder.encode_text_query([sorgu], text_embedder)[0]
    return store.search_images(query_vec, k=k, query_text=sorgu)
