"""SQLite ve numpy tabanlı yerel vektör ve görsel önbellek deposu."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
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


def _pack_vector(vec: np.ndarray) -> bytes:
    arr = np.asarray(vec, dtype=np.float16).ravel()
    return arr.tobytes()


def _unpack_vector(blob: bytes) -> np.ndarray:
    return np.frombuffer(blob, dtype=np.float16).astype(np.float32)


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
        else:
            self.image_cache_dir = (
                Path(image_cache_dir).resolve()
                if image_cache_dir is not None
                else None
            )

        self._lock = threading.RLock()
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA foreign_keys = ON;")
            self._conn.executescript(_SCHEMA_SQL)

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
