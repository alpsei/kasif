"""SQLite ve numpy tabanlı yerel vektör ve görsel önbellek deposu."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import re
import sqlite3
import threading
from typing import Sequence

import numpy as np

from kasif.chunkers.belge import TextChunk
from kasif.chunkers.pdf_docx import ExtractedImage

VALID_TYPES = frozenset({"belge", "kod"})
VALID_FILTER_TYPES = frozenset({"hepsi", "belge", "kod"})

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS files (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    path TEXT NOT NULL UNIQUE,
    hash TEXT NOT NULL,
    mtime REAL NOT NULL,
    tur TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS chunks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    file_id INTEGER NOT NULL,
    start_line INTEGER NOT NULL,
    end_line INTEGER NOT NULL,
    text TEXT NOT NULL,
    tur TEXT NOT NULL,
    vec BLOB NOT NULL,
    FOREIGN KEY (file_id) REFERENCES files(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS images (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    file_id INTEGER NOT NULL,
    position INTEGER NOT NULL,
    image_path TEXT NOT NULL,
    mime_type TEXT NOT NULL,
    FOREIGN KEY (file_id) REFERENCES files(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS image_embeddings (
    path TEXT PRIMARY KEY,
    mtime REAL NOT NULL,
    size INTEGER NOT NULL,
    embedding BLOB NOT NULL,
    width INTEGER NOT NULL,
    height INTEGER NOT NULL,
    ocr_text TEXT,
    source_pdf TEXT,
    page_number INTEGER
);

CREATE INDEX IF NOT EXISTS idx_chunks_file_id ON chunks(file_id);
CREATE INDEX IF NOT EXISTS idx_chunks_tur ON chunks(tur);
CREATE INDEX IF NOT EXISTS idx_images_file_pos ON images(file_id, position);
"""


@dataclass(frozen=True)
class FileRecord:
    """Veritabanında kayıtlı bir dosyanın özeti."""

    id: int
    path: str
    hash: str
    mtime: float
    tur: str


@dataclass(frozen=True)
class ImageRecord:
    """Bir dosya ve sayfa/paragraf konumuyla ilişkili görsel kaydı."""

    id: int
    file_id: int
    position: int
    image_path: str
    mime_type: str


@dataclass(frozen=True)
class SearchResult:
    """Kosinüs benzerliği aramasından dönen tek bir sonuç."""

    path: str
    start_line: int
    end_line: int
    text: str
    tur: str
    score: float
    image_ids: tuple[int, ...] = ()


@dataclass(frozen=True)
class ImageEmbeddingRecord:
    """image_embeddings tablosundaki yerel görsel kaydının meta verisi."""

    path: str
    mtime: float
    size: int
    width: int
    height: int
    ocr_text: str | None = None
    source_pdf: str | None = None
    page_number: int | None = None


@dataclass(frozen=True)
class ImageSearchResult:
    """Görsel benzerlik (ve isteğe bağlı OCR FTS5 hibrit) aramasından dönen tek bir sonuç."""

    path: str
    score: float
    width: int
    height: int
    size: int
    mtime: float
    ocr_snippet: str = ""
    match_source: str = "görsel"
    visual_score: float = 0.0
    ocr_score: float = 0.0
    source_pdf: str | None = None
    page_number: int | None = None


_OCR_TOKEN_RE = re.compile(r"[a-z0-9_]+")
_TR_FOLD_TABLE = str.maketrans(
    {
        "İ": "i",
        "I": "i",
        "ı": "i",
        "Ç": "c",
        "ç": "c",
        "Ğ": "g",
        "ğ": "g",
        "Ö": "o",
        "ö": "o",
        "Ş": "s",
        "ş": "s",
        "Ü": "u",
        "ü": "u",
    }
)


def _fold_turkish_lower(text: str) -> str:
    """Türkçe karakterleri ve büyük/küçük harfleri arama için tutarlı biçime indirger."""
    return text.translate(_TR_FOLD_TABLE).lower().replace("\u0307", "")


def _normalize_ocr_for_fts(text: str) -> str:
    """OCR metnini FTS5 indeksleme için Türkçe/büyük-küçük harf duyarsız hale getirir."""
    folded = _fold_turkish_lower(text)
    raw_tokens = _OCR_TOKEN_RE.findall(folded)
    expanded: list[str] = []
    for tok in raw_tokens:
        expanded.append(tok)
        if "_" in tok:
            parts = [p for p in tok.split("_") if p]
            if len(parts) > 1:
                expanded.extend(parts)
    return " ".join(expanded)


def _extract_query_tokens(query: str) -> list[str]:
    """Kullanıcı sorgusundan özel karakterlerden arındırılmış benzersiz FTS5 terimleri çıkarır."""
    folded = _fold_turkish_lower(query)
    seen: set[str] = set()
    tokens: list[str] = []
    for tok in _OCR_TOKEN_RE.findall(folded):
        if tok not in seen:
            seen.add(tok)
            tokens.append(tok)
    return tokens


def _build_fts_match_expression(tokens: Sequence[str]) -> str:
    """SQLite FTS5 için güvenli OR sorgusu üretir (özel karakter enjeksiyonuna kapalı)."""
    clauses: list[str] = []
    for tok in tokens:
        if len(tok) >= 3:
            clauses.append(f'"{tok}"*')
        else:
            clauses.append(f'"{tok}"')
    return " OR ".join(clauses)


def _build_ocr_snippet(
    ocr_text: str, query_tokens: Sequence[str], *, max_chars: int = 140
) -> str:
    """OCR metninden eşleşen terim çevresinde kısa ve okunaklı bir özet çıkarır."""
    clean = " ".join(ocr_text.split())
    if not clean:
        return ""
    if len(clean) <= max_chars:
        return clean

    folded = _fold_turkish_lower(clean)
    hit_pos = -1
    for tok in query_tokens:
        pos = folded.find(tok)
        if pos != -1:
            hit_pos = pos
            break

    if hit_pos <= 0:
        return clean[: max_chars - 3].rstrip() + "..."

    start = max(0, hit_pos - max_chars // 3)
    end = min(len(clean), start + max_chars)
    if end - start < max_chars and start > 0:
        start = max(0, end - max_chars)

    snippet = clean[start:end].strip()
    if start > 0:
        snippet = "..." + snippet
    if end < len(clean):
        snippet = snippet.rstrip() + "..."
    return snippet


def _combine_hybrid_image_score(
    visual_raw: float,
    ocr_score: float,
) -> tuple[float, str]:
    """Görsel benzerlik ve OCR FTS5 skorunu dengeli biçimde birleştirir.

    - Metinsiz / OCR eşleşmesi olmayan fotoğraflarda saf görsel skor korunur (`görsel`).
    - OCR'da güçlü terim eşleşmesi olan slayt/ekran görüntüleri öne çıkar (`hibrit` / `metin`).
    """
    if ocr_score <= 0.0:
        return float(visual_raw), "görsel"

    v_clamped = max(0.0, min(1.0, float(visual_raw)))
    ocr_weighted = 0.80 * max(0.0, min(1.0, float(ocr_score)))
    hybrid = min(
        1.0,
        max(v_clamped, ocr_weighted) + 0.20 * min(v_clamped, ocr_weighted),
    )
    match_source = "hibrit" if v_clamped >= 0.20 else "metin"
    return float(hybrid), match_source


def _pack_vector(vec: np.ndarray) -> bytes:
    arr = np.asarray(vec, dtype=np.float16).ravel()
    return arr.tobytes()


def _unpack_vector(blob: bytes) -> np.ndarray:
    return np.frombuffer(blob, dtype=np.float16).astype(np.float32)


def _pack_float32_vector(vec: np.ndarray) -> bytes:
    arr = np.asarray(vec, dtype=np.float32).ravel()
    return arr.tobytes()


def _unpack_float32_vector(blob: bytes) -> np.ndarray:
    return np.frombuffer(blob, dtype=np.float32).copy()


def _l2_normalize_rows(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms = np.where(norms == 0.0, 1.0, norms)
    return matrix / norms


class IndexStore:
    """Dosya, parça vektörleri ve çıkarılan görselleri SQLite üzerinde tutan depo."""

    def __init__(
        self,
        db_path: str | Path,
        *,
        image_cache_dir: str | Path | None = None,
        pdf_images_dir: str | Path | None = None,
    ) -> None:
        self.db_path = str(db_path)
        if self.db_path != ":memory:":
            resolved_db = Path(self.db_path).resolve()
            resolved_db.parent.mkdir(parents=True, exist_ok=True)
            self.image_cache_dir: Path | None = (
                Path(image_cache_dir).resolve()
                if image_cache_dir is not None
                else resolved_db.parent / ".kasif_images"
            )
            self.pdf_images_dir: Path | None = (
                Path(pdf_images_dir).resolve()
                if pdf_images_dir is not None
                else resolved_db.parent / "pdf_images"
            )
        else:
            self.image_cache_dir = (
                Path(image_cache_dir).resolve()
                if image_cache_dir is not None
                else None
            )
            self.pdf_images_dir = (
                Path(pdf_images_dir).resolve()
                if pdf_images_dir is not None
                else None
            )

        self._lock = threading.RLock()
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA foreign_keys = ON;")
            self._conn.executescript(_SCHEMA_SQL)
            self._ensure_image_ocr_schema()

    def _ensure_image_ocr_schema(self) -> None:
        """Mevcut index.db üzerinde ocr_text sütununu ve image_ocr_fts sanal tablosunu güvenle kurar."""
        columns = {
            str(row["name"])
            for row in self._conn.execute(
                "PRAGMA table_info(image_embeddings)"
            ).fetchall()
        }
        if "ocr_text" not in columns:
            self._conn.execute(
                "ALTER TABLE image_embeddings ADD COLUMN ocr_text TEXT"
            )
        if "source_pdf" not in columns:
            self._conn.execute(
                "ALTER TABLE image_embeddings ADD COLUMN source_pdf TEXT"
            )
        if "page_number" not in columns:
            self._conn.execute(
                "ALTER TABLE image_embeddings ADD COLUMN page_number INTEGER"
            )
        self._conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_image_embeddings_source_pdf ON image_embeddings(source_pdf)"
        )

        self._conn.execute(
            """
            CREATE VIRTUAL TABLE IF NOT EXISTS image_ocr_fts USING fts5(
                path UNINDEXED,
                ocr_text,
                ocr_folded,
                tokenize = 'unicode61 remove_diacritics 2 tokenchars ''_'''
            )
            """
        )

        # Mevcut veritabanında dolu ocr_text olup FTS5 tablosunda eksik kalan satırları senkronla
        missing_rows = self._conn.execute(
            """
            SELECT e.path, e.ocr_text
            FROM image_embeddings AS e
            WHERE e.ocr_text IS NOT NULL AND TRIM(e.ocr_text) != ''
              AND NOT EXISTS (
                  SELECT 1 FROM image_ocr_fts AS f WHERE f.path = e.path
              )
            """
        ).fetchall()
        if missing_rows:
            with self._conn:
                self._conn.executemany(
                    "INSERT INTO image_ocr_fts (path, ocr_text, ocr_folded) VALUES (?, ?, ?)",
                    [
                        (
                            str(row["path"]),
                            str(row["ocr_text"]),
                            _normalize_ocr_for_fts(str(row["ocr_text"])),
                        )
                        for row in missing_rows
                    ],
                )

    def __enter__(self) -> IndexStore:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def _get_image_paths_for_file(self, path: str) -> list[str]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT i.image_path
                FROM images AS i
                JOIN files AS f ON f.id = i.file_id
                WHERE f.path = ?
                """,
                (path,),
            ).fetchall()
        return [str(row["image_path"]) for row in rows]

    def _cleanup_disk_images(
        self,
        paths: Sequence[str],
        *,
        keep: set[str] | None = None,
    ) -> None:
        keep_set = keep or set()
        parents: set[Path] = set()
        for raw in paths:
            if raw in keep_set:
                continue
            img_path = Path(raw)
            if img_path.exists() and img_path.is_file():
                try:
                    img_path.unlink()
                    parents.add(img_path.parent)
                except OSError:
                    pass

        for parent in parents:
            if self.image_cache_dir is None:
                continue
            try:
                if (
                    parent != self.image_cache_dir
                    and parent.resolve().is_relative_to(self.image_cache_dir.resolve())
                    and parent.exists()
                    and not any(parent.iterdir())
                ):
                    parent.rmdir()
            except OSError:
                pass

    def get_files(self) -> dict[str, FileRecord]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT id, path, hash, mtime, tur FROM files"
            ).fetchall()
        return {
            row["path"]: FileRecord(
                id=row["id"],
                path=row["path"],
                hash=row["hash"],
                mtime=row["mtime"],
                tur=row["tur"],
            )
            for row in rows
        }

    def upsert_file(
        self,
        *,
        path: str,
        file_hash: str,
        mtime: float,
        tur: str,
        chunks: Sequence[TextChunk],
        vectors: np.ndarray,
        images: Sequence[ExtractedImage] = (),
    ) -> int:
        if tur not in VALID_TYPES:
            raise ValueError(f"Geçersiz tür: {tur!r}. Beklenen: 'belge' veya 'kod'.")
        if len(chunks) != len(vectors):
            raise ValueError("Parça sayısı ile vektör sayısı eşleşmiyor.")

        with self._lock:
            old_image_paths = self._get_image_paths_for_file(path)

            with self._conn:
                self._conn.execute("DELETE FROM files WHERE path = ?", (path,))
                cursor = self._conn.execute(
                    "INSERT INTO files (path, hash, mtime, tur) VALUES (?, ?, ?, ?)",
                    (path, file_hash, mtime, tur),
                )
                file_id = int(cursor.lastrowid)

                if chunks:
                    rows = [
                        (
                            file_id,
                            chunk.start_line,
                            chunk.end_line,
                            chunk.text,
                            tur,
                            _pack_vector(vectors[idx]),
                        )
                        for idx, chunk in enumerate(chunks)
                    ]
                    self._conn.executemany(
                        """
                        INSERT INTO chunks (file_id, start_line, end_line, text, tur, vec)
                        VALUES (?, ?, ?, ?, ?, ?)
                        """,
                        rows,
                    )

                if images:
                    image_rows = [
                        (file_id, img.position, img.image_path, img.mime_type)
                        for img in images
                    ]
                    self._conn.executemany(
                        """
                        INSERT INTO images (file_id, position, image_path, mime_type)
                        VALUES (?, ?, ?, ?)
                        """,
                        image_rows,
                    )

        new_image_paths = {img.image_path for img in images}
        self._cleanup_disk_images(old_image_paths, keep=new_image_paths)
        return file_id

    def delete_file(self, path: str) -> bool:
        with self._lock:
            old_image_paths = self._get_image_paths_for_file(path)
            with self._conn:
                cursor = self._conn.execute("DELETE FROM files WHERE path = ?", (path,))
            deleted = cursor.rowcount > 0
        if deleted:
            self._cleanup_disk_images(old_image_paths)
        self.delete_image_embeddings_for_pdf(path)
        return deleted

    def prune_orphan_images(self) -> int:
        """Veritabanında kaydı kalmamış sahipsiz .kasif_images dosyalarını diskten temizler."""
        if self.image_cache_dir is None or not self.image_cache_dir.exists():
            return 0

        with self._lock:
            rows = self._conn.execute("SELECT image_path FROM images").fetchall()
        live_paths = {str(Path(row["image_path"]).resolve()) for row in rows}

        removed = 0
        cache_root = self.image_cache_dir.resolve()
        for item in list(cache_root.rglob("*")):
            if item.is_file():
                resolved = str(item.resolve())
                if resolved not in live_paths:
                    try:
                        item.unlink()
                        removed += 1
                    except OSError:
                        pass

        # Boş alt klasörleri (en derinden başlayarak) sil
        subdirs = sorted(
            (p for p in cache_root.rglob("*") if p.is_dir()),
            key=lambda p: len(p.parts),
            reverse=True,
        )
        for subdir in subdirs:
            try:
                if not any(subdir.iterdir()):
                    subdir.rmdir()
            except OSError:
                pass
        return removed

    def get_images_for_range(
        self, path: str, start: int, end: int
    ) -> list[ImageRecord]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT i.id, i.file_id, i.position, i.image_path, i.mime_type
                FROM images AS i
                JOIN files AS f ON f.id = i.file_id
                WHERE f.path = ? AND i.position BETWEEN ? AND ?
                ORDER BY i.position, i.id
                """,
                (path, start, end),
            ).fetchall()
        return [
            ImageRecord(
                id=int(row["id"]),
                file_id=int(row["file_id"]),
                position=int(row["position"]),
                image_path=str(row["image_path"]),
                mime_type=str(row["mime_type"]),
            )
            for row in rows
        ]

    def count_files(self) -> int:
        with self._lock:
            row = self._conn.execute("SELECT COUNT(*) AS cnt FROM files").fetchone()
        return int(row["cnt"])

    def count_chunks(self) -> int:
        with self._lock:
            row = self._conn.execute("SELECT COUNT(*) AS cnt FROM chunks").fetchone()
        return int(row["cnt"])

    def get_all_chunk_texts(self) -> list[str]:
        """İndeksteki tüm belge/kod parçalarının ham metinlerini salt okunur döndürür."""
        with self._lock:
            rows = self._conn.execute("SELECT text FROM chunks").fetchall()
        return [str(row["text"]) for row in rows]

    def count_images(self) -> int:
        with self._lock:
            row = self._conn.execute("SELECT COUNT(*) AS cnt FROM images").fetchone()
        return int(row["cnt"])

    def _get_image_ids(self, file_id: int, start: int, end: int) -> tuple[int, ...]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT id FROM images
                WHERE file_id = ? AND position BETWEEN ? AND ?
                ORDER BY position, id
                """,
                (file_id, start, end),
            ).fetchall()
        return tuple(int(row["id"]) for row in rows)

    def search(
        self,
        query_vec: np.ndarray,
        *,
        tur: str = "hepsi",
        k: int = 5,
    ) -> list[SearchResult]:
        if k <= 0:
            raise ValueError("k pozitif bir tam sayı olmalıdır.")
        if tur not in VALID_FILTER_TYPES:
            raise ValueError(
                f"Geçersiz tür filtresi: {tur!r}. Beklenen: 'hepsi', 'belge' veya 'kod'."
            )

        with self._lock:
            if tur == "hepsi":
                rows = self._conn.execute(
                    """
                    SELECT c.file_id, f.path, c.start_line, c.end_line, c.text, c.tur, c.vec
                    FROM chunks AS c
                    JOIN files AS f ON f.id = c.file_id
                    """
                ).fetchall()
            else:
                rows = self._conn.execute(
                    """
                    SELECT c.file_id, f.path, c.start_line, c.end_line, c.text, c.tur, c.vec
                    FROM chunks AS c
                    JOIN files AS f ON f.id = c.file_id
                    WHERE c.tur = ?
                    """,
                    (tur,),
                ).fetchall()

        if not rows:
            return []

        q = np.asarray(query_vec, dtype=np.float32).ravel()
        q_norm = float(np.linalg.norm(q))
        if q_norm > 0.0:
            q = q / q_norm

        matrix = np.stack([_unpack_vector(row["vec"]) for row in rows], axis=0)
        matrix = _l2_normalize_rows(matrix)
        scores = matrix @ q

        top_k = min(k, len(rows))
        top_indices = np.argsort(scores)[::-1][:top_k]

        results: list[SearchResult] = []
        for idx in top_indices:
            row = rows[idx]
            start_line = int(row["start_line"])
            end_line = int(row["end_line"])
            image_ids = self._get_image_ids(int(row["file_id"]), start_line, end_line)
            results.append(
                SearchResult(
                    path=row["path"],
                    start_line=start_line,
                    end_line=end_line,
                    text=row["text"],
                    tur=row["tur"],
                    score=float(scores[idx]),
                    image_ids=image_ids,
                )
            )
        return results

    # --- Görsel Embedding Deposu (image_embeddings + image_ocr_fts) ---

    def _sync_ocr_fts_locked(self, path: str, ocr_text: str | None) -> None:
        self._conn.execute("DELETE FROM image_ocr_fts WHERE path = ?", (path,))
        if ocr_text is not None and ocr_text.strip():
            folded = _normalize_ocr_for_fts(ocr_text)
            if folded:
                self._conn.execute(
                    "INSERT INTO image_ocr_fts (path, ocr_text, ocr_folded) VALUES (?, ?, ?)",
                    (path, ocr_text, folded),
                )

    def get_image_embeddings(self) -> dict[str, ImageEmbeddingRecord]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT path, mtime, size, width, height, ocr_text, source_pdf, page_number
                FROM image_embeddings
                """
            ).fetchall()
        return {
            str(row["path"]): ImageEmbeddingRecord(
                path=str(row["path"]),
                mtime=float(row["mtime"]),
                size=int(row["size"]),
                width=int(row["width"]),
                height=int(row["height"]),
                ocr_text=None if row["ocr_text"] is None else str(row["ocr_text"]),
                source_pdf=None if row["source_pdf"] is None else str(row["source_pdf"]),
                page_number=None if row["page_number"] is None else int(row["page_number"]),
            )
            for row in rows
        }

    def get_image_embedding(self, path: str) -> ImageEmbeddingRecord | None:
        """Belirtilen görsel yolunun image_embeddings tablosunda kayıtlı olup olmadığını kontrol eder."""
        resolved = str(Path(path).expanduser().resolve())
        with self._lock:
            row = self._conn.execute(
                """
                SELECT path, mtime, size, width, height, ocr_text, source_pdf, page_number
                FROM image_embeddings
                WHERE path = ? OR path = ?
                LIMIT 1
                """,
                (path, resolved),
            ).fetchone()
            if row is not None:
                return ImageEmbeddingRecord(
                    path=str(row["path"]),
                    mtime=float(row["mtime"]),
                    size=int(row["size"]),
                    width=int(row["width"]),
                    height=int(row["height"]),
                    ocr_text=None if row["ocr_text"] is None else str(row["ocr_text"]),
                    source_pdf=None if row["source_pdf"] is None else str(row["source_pdf"]),
                    page_number=None if row["page_number"] is None else int(row["page_number"]),
                )
            # Windows'ta büyük/küçük harf farkı için güvenli normalleştirme kontrolü
            target_norm = os.path.normcase(resolved)
            all_rows = self._conn.execute(
                """
                SELECT path, mtime, size, width, height, ocr_text, source_pdf, page_number
                FROM image_embeddings
                """
            ).fetchall()
        for r in all_rows:
            if os.path.normcase(str(Path(str(r["path"])).resolve())) == target_norm:
                return ImageEmbeddingRecord(
                    path=str(r["path"]),
                    mtime=float(r["mtime"]),
                    size=int(r["size"]),
                    width=int(r["width"]),
                    height=int(r["height"]),
                    ocr_text=None if r["ocr_text"] is None else str(r["ocr_text"]),
                    source_pdf=None if r["source_pdf"] is None else str(r["source_pdf"]),
                    page_number=None if r["page_number"] is None else int(r["page_number"]),
                )
        return None

    def upsert_image_embedding(
        self,
        *,
        path: str,
        mtime: float,
        size: int,
        embedding: np.ndarray,
        width: int,
        height: int,
        ocr_text: str | None = None,
        source_pdf: str | None = None,
        page_number: int | None = None,
    ) -> None:
        blob = _pack_float32_vector(embedding)
        with self._lock:
            with self._conn:
                self._conn.execute(
                    """
                    INSERT INTO image_embeddings (
                        path, mtime, size, embedding, width, height,
                        ocr_text, source_pdf, page_number
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(path) DO UPDATE SET
                        mtime = excluded.mtime,
                        size = excluded.size,
                        embedding = excluded.embedding,
                        width = excluded.width,
                        height = excluded.height,
                        ocr_text = excluded.ocr_text,
                        source_pdf = excluded.source_pdf,
                        page_number = excluded.page_number
                    """,
                    (
                        path,
                        float(mtime),
                        int(size),
                        blob,
                        int(width),
                        int(height),
                        ocr_text,
                        source_pdf,
                        None if page_number is None else int(page_number),
                    ),
                )
                self._sync_ocr_fts_locked(path, ocr_text)

    def _cleanup_pdf_cache_files(
        self,
        paths: Sequence[str],
        *,
        keep: set[str] | None = None,
    ) -> None:
        if self.pdf_images_dir is None:
            return
        keep_set = keep or set()
        cache_root = self.pdf_images_dir.resolve()
        parents: set[Path] = set()
        for raw in paths:
            if raw in keep_set:
                continue
            p = Path(raw)
            try:
                resolved = p.resolve()
                if not resolved.is_relative_to(cache_root):
                    continue
                if resolved.exists() and resolved.is_file():
                    resolved.unlink()
                    parents.add(resolved.parent)
            except OSError:
                pass

        for parent in parents:
            try:
                if (
                    parent != cache_root
                    and parent.resolve().is_relative_to(cache_root)
                    and parent.exists()
                    and not any(parent.iterdir())
                ):
                    parent.rmdir()
            except OSError:
                pass

    def delete_image_embeddings_for_pdf(
        self,
        source_pdf: str,
        *,
        keep_paths: set[str] | None = None,
    ) -> int:
        """Bir PDF kaynağına ait görsel embedding kayıtlarını ve önbellek dosyalarını temizler."""
        keep_set = keep_paths or set()
        with self._lock:
            rows = self._conn.execute(
                "SELECT path FROM image_embeddings WHERE source_pdf = ?",
                (source_pdf,),
            ).fetchall()
            to_remove = [str(r["path"]) for r in rows if str(r["path"]) not in keep_set]
            if not to_remove:
                return 0
            with self._conn:
                for p in to_remove:
                    self._conn.execute("DELETE FROM image_embeddings WHERE path = ?", (p,))
                    self._conn.execute("DELETE FROM image_ocr_fts WHERE path = ?", (p,))
        self._cleanup_pdf_cache_files(to_remove, keep=keep_set)
        return len(to_remove)

    def prune_orphan_pdf_images(self) -> int:
        """Veritabanında kaydı kalmamış sahipsiz pdf_images dosyalarını diskten temizler."""
        if self.pdf_images_dir is None or not self.pdf_images_dir.exists():
            return 0

        with self._lock:
            rows = self._conn.execute(
                "SELECT path FROM image_embeddings WHERE source_pdf IS NOT NULL"
            ).fetchall()
        live_paths = {str(Path(str(row["path"])).resolve()) for row in rows}

        removed = 0
        cache_root = self.pdf_images_dir.resolve()
        for item in list(cache_root.rglob("*")):
            if item.is_file():
                resolved = str(item.resolve())
                if resolved not in live_paths:
                    try:
                        item.unlink()
                        removed += 1
                    except OSError:
                        pass

        subdirs = sorted(
            (p for p in cache_root.rglob("*") if p.is_dir()),
            key=lambda p: len(p.parts),
            reverse=True,
        )
        for subdir in subdirs:
            try:
                if not any(subdir.iterdir()):
                    subdir.rmdir()
            except OSError:
                pass
        return removed

    def update_image_ocr(self, path: str, ocr_text: str) -> bool:
        """Mevcut bir görsel kaydının OCR metnini SigLIP vektörüne dokunmadan günceller."""
        with self._lock:
            with self._conn:
                cursor = self._conn.execute(
                    "UPDATE image_embeddings SET ocr_text = ? WHERE path = ?",
                    (ocr_text, path),
                )
                if cursor.rowcount > 0:
                    self._sync_ocr_fts_locked(path, ocr_text)
                    return True
        return False

    def delete_image_embedding(self, path: str) -> bool:
        with self._lock:
            with self._conn:
                cursor = self._conn.execute(
                    "DELETE FROM image_embeddings WHERE path = ?",
                    (path,),
                )
                self._conn.execute("DELETE FROM image_ocr_fts WHERE path = ?", (path,))
        return cursor.rowcount > 0

    def count_image_embeddings(self) -> int:
        with self._lock:
            row = self._conn.execute(
                "SELECT COUNT(*) AS cnt FROM image_embeddings"
            ).fetchone()
        return int(row["cnt"])

    def _query_ocr_fts_scores(
        self, query_tokens: Sequence[str]
    ) -> dict[str, float]:
        """image_ocr_fts tablosunda terim eşleşmesi + BM25 tabanlı 0..1 arası skor döndürür."""
        if not query_tokens:
            return {}

        match_expr = _build_fts_match_expression(query_tokens)
        try:
            with self._lock:
                fts_rows = self._conn.execute(
                    """
                    SELECT path, ocr_folded, bm25(image_ocr_fts) AS rank
                    FROM image_ocr_fts
                    WHERE ocr_folded MATCH ?
                    """,
                    (match_expr,),
                ).fetchall()
        except sqlite3.OperationalError:
            return {}

        if not fts_rows:
            return {}

        scores: dict[str, float] = {}
        total_terms = max(1, len(query_tokens))
        for row in fts_rows:
            path = str(row["path"])
            folded_tokens = set(str(row["ocr_folded"]).split())
            matched_weight = 0.0
            for q_tok in query_tokens:
                if q_tok in folded_tokens:
                    matched_weight += 1.0
                elif len(q_tok) >= 3 and any(
                    doc_tok.startswith(q_tok) for doc_tok in folded_tokens
                ):
                    matched_weight += 0.7
            coverage = matched_weight / total_terms
            bm25_pos = max(0.0, -float(row["rank"]))
            bm25_norm = bm25_pos / (bm25_pos + 2.0)
            ocr_score = 0.70 * coverage + 0.30 * bm25_norm
            if ocr_score > 0.0:
                scores[path] = min(1.0, float(ocr_score))
        return scores

    def search_images(
        self,
        query_vec: np.ndarray,
        *,
        k: int = 12,
        query_text: str | None = None,
    ) -> list[ImageSearchResult]:
        if k <= 0:
            raise ValueError("k pozitif bir tam sayı olmalıdır.")

        with self._lock:
            rows = self._conn.execute(
                """
                SELECT path, mtime, size, embedding, width, height, ocr_text, source_pdf, page_number
                FROM image_embeddings
                """
            ).fetchall()

        if not rows:
            return []

        q = np.asarray(query_vec, dtype=np.float32).ravel()
        q_norm = float(np.linalg.norm(q))
        if q_norm > 0.0:
            q = q / q_norm

        matrix = np.stack([_unpack_float32_vector(row["embedding"]) for row in rows], axis=0)
        matrix = _l2_normalize_rows(matrix)
        visual_scores = matrix @ q

        query_tokens = _extract_query_tokens(query_text) if query_text else []
        ocr_scores = self._query_ocr_fts_scores(query_tokens) if query_tokens else {}

        candidates: list[ImageSearchResult] = []
        for idx, row in enumerate(rows):
            path = str(row["path"])
            vis_score = float(visual_scores[idx])
            ocr_score = float(ocr_scores.get(path, 0.0))
            final_score, match_source = _combine_hybrid_image_score(vis_score, ocr_score)
            ocr_raw = "" if row["ocr_text"] is None else str(row["ocr_text"])
            snippet = (
                _build_ocr_snippet(ocr_raw, query_tokens)
                if ocr_score > 0.0 and ocr_raw
                else ""
            )
            candidates.append(
                ImageSearchResult(
                    path=path,
                    score=final_score,
                    width=int(row["width"]),
                    height=int(row["height"]),
                    size=int(row["size"]),
                    mtime=float(row["mtime"]),
                    ocr_snippet=snippet,
                    match_source=match_source,
                    visual_score=vis_score,
                    ocr_score=ocr_score,
                    source_pdf=None if row["source_pdf"] is None else str(row["source_pdf"]),
                    page_number=None if row["page_number"] is None else int(row["page_number"]),
                )
            )

        candidates.sort(
            key=lambda item: (item.score, item.ocr_score, item.visual_score),
            reverse=True,
        )
        return candidates[: min(k, len(candidates))]
