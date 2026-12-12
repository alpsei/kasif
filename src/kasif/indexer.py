"""Klasör tarama, artımlı indeksleme, silineni temizleme ve arama akışı."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path
from typing import Sequence
import warnings

import numpy as np

from kasif.chunkers.belge import TextChunk, chunk_document
from kasif.chunkers.kod import CODE_EXTENSIONS, chunk_code
from kasif.chunkers.pdf_docx import (
    ExtractedImage,
    OptionalDependencyError,
    extract_docx,
    extract_pdf,
)
from kasif.embed import Embedder
from kasif.store import IndexStore, SearchResult

DOCUMENT_EXTENSIONS = frozenset({".md", ".txt", ".pdf", ".docx"})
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


def _extract_file(
    path: Path,
    *,
    root: Path,
    file_hash: str,
    image_cache_dir: Path | None,
    min_words: int,
    max_words: int,
    overlap_words: int,
) -> tuple[str, list[TextChunk], list[ExtractedImage]]:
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
        return "kod", chunks, []

    if suffix == ".pdf":
        extracted = extract_pdf(
            path,
            image_cache_dir=image_cache_dir,
            file_key=file_hash,
            min_words=min_words,
            max_words=max_words,
            overlap_words=overlap_words,
        )
        return "belge", extracted.chunks, extracted.images

    if suffix == ".docx":
        extracted = extract_docx(
            path,
            image_cache_dir=image_cache_dir,
            file_key=file_hash,
            min_words=min_words,
            max_words=max_words,
            overlap_words=overlap_words,
        )
        return "belge", extracted.chunks, extracted.images

    chunks = chunk_document(
        path,
        min_words=min_words,
        max_words=max_words,
        overlap_words=overlap_words,
    )
    return "belge", chunks, []


def index_folder(
    folder: str | Path,
    store: IndexStore,
    embedder: Embedder,
    *,
    min_words: int = 200,
    max_words: int = 400,
    overlap_words: int = 40,
) -> IndexStats:
    """Klasördeki yeni/değişen belge ve kod dosyalarını indeksler, silinenleri temizler."""
    root = Path(folder).resolve()
    current_paths = {str(p): p for p in scan_folder(root)}
    existing_files = store.get_files()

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

    for path_str, path in current_paths.items():
        file_hash = compute_file_hash(path)
        existing = existing_files.get(path_str)
        if existing is not None and existing.hash == file_hash:
            unchanged += 1
            continue

        try:
            tur, chunks, images = _extract_file(
                path,
                root=root,
                file_hash=file_hash,
                image_cache_dir=store.image_cache_dir,
                min_words=min_words,
                max_words=max_words,
                overlap_words=overlap_words,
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


def sync_targets(
    targets: Sequence[str | Path],
    store: IndexStore,
    embedder: Embedder,
    *,
    min_words: int = 200,
    max_words: int = 400,
    overlap_words: int = 40,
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

    for target in existing_targets:
        stats = index_folder(
            target,
            store,
            embedder,
            min_words=min_words,
            max_words=max_words,
            overlap_words=overlap_words,
        )
        added += stats.added
        updated += stats.updated
        unchanged += stats.unchanged
        deleted += stats.deleted
        chunks_indexed += stats.chunks_indexed
        images_extracted += stats.images_extracted
        skipped += stats.skipped
        warnings_all.extend(stats.warnings)

    store.prune_orphan_images()

    return IndexStats(
        added=added,
        updated=updated,
        unchanged=unchanged,
        deleted=deleted,
        chunks_indexed=chunks_indexed,
        images_extracted=images_extracted,
        skipped=skipped,
        warnings=tuple(warnings_all),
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
