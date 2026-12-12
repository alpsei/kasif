"""Kâşif Türkçe anlamsal arama değerlendirme ve kıyaslama betiği.

Ölçülen metrikler:
- Recall@1 ve Recall@5 (genel, belge, kod)
- Ortalama sorgu süresi (ms)
- float16 vs float32 arama doğruluğu ve SQLite veritabanı boyutu farkı
- Tüm korpus yerine ara() + getir() kullanımında karakter / yaklaşık token tasarrufu
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import sqlite3
import sys
import tempfile
import time
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from kasif.chunkers.pdf_docx import extract_docx, read_docx_paragraphs, read_pdf_pages
from kasif.embed import BilgeEmbedder
from kasif.indexer import index_folder, scan_folder
from kasif.store import IndexStore, SearchResult

DEFAULT_MODEL_PATH = "BILGEM-AI/Bilge-embedding-1B"
DEFAULT_CORPUS_DIR = REPO_ROOT / "eval" / "corpus"
DEFAULT_QUESTIONS_PATH = REPO_ROOT / "eval" / "sorular.json"
DEFAULT_REPORT_PATH = REPO_ROOT / "eval" / "rapor.md"


@dataclass(frozen=True)
class QuestionOutcome:
    qid: str
    tur: str
    sorgu: str
    expected_rel: str
    hit_at_1: bool
    hit_at_5: bool
    top1_rel: str
    top1_score: float
    latency_ms: float
    kasif_chars: int


def _normalize_rel(path: str, corpus_root: Path) -> str:
    return Path(path).resolve().relative_to(corpus_root.resolve()).as_posix()


def _is_hit(
    result: SearchResult,
    expected_rel: str,
    expected_keywords: list[str],
    corpus_root: Path,
) -> bool:
    actual_rel = _normalize_rel(result.path, corpus_root)
    if actual_rel != expected_rel:
        return False
    lower_text = result.text.lower()
    return any(kw.lower() in lower_text for kw in expected_keywords)


def _format_ara_output(results: list[SearchResult], max_snippet_chars: int = 240) -> str:
    if not results:
        return "Eşleşen sonuç bulunamadı."
    lines: list[str] = []
    for idx, item in enumerate(results, start=1):
        clean = " ".join(item.text.split())
        snippet = (
            clean
            if len(clean) <= max_snippet_chars
            else clean[: max_snippet_chars - 3].rstrip() + "..."
        )
        lines.append(
            f"[{idx}] {item.path}:{item.start_line}-{item.end_line} "
            f"(skor: {item.score:.3f}, tür: {item.tur})\n{snippet}"
        )
    return "\n\n".join(lines)


def _read_getir_output(item: SearchResult) -> str:
    target = Path(item.path)
    suffix = target.suffix.lower()
    if suffix == ".pdf":
        return read_pdf_pages(target, item.start_line, item.end_line)
    if suffix == ".docx":
        return read_docx_paragraphs(target, item.start_line, item.end_line)
    all_lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
    selected = all_lines[item.start_line - 1 : item.end_line]
    numbered = [
        f"{ln}: {txt}" for ln, txt in enumerate(selected, start=item.start_line)
    ]
    return f"{target} (satır {item.start_line}-{item.end_line}):\n" + "\n".join(numbered)


def _measure_full_corpus_chars(corpus_root: Path) -> int:
    total_chars = 0
    for file_path in scan_folder(corpus_root):
        if file_path.suffix.lower() == ".docx":
            extracted = extract_docx(file_path)
            total_chars += sum(len(c.text) for c in extracted.chunks)
        else:
            total_chars += len(file_path.read_text(encoding="utf-8", errors="replace"))
    return total_chars


def _build_float32_db(
    f16_db_path: Path,
    f32_db_path: Path,
    embedder: BilgeEmbedder,
) -> None:
    """Aynı parça metinlerini float32 BLOB ile ikinci bir SQLite veritabanına yazar."""
    src_conn = sqlite3.connect(f16_db_path)
    src_conn.row_factory = sqlite3.Row
    files = src_conn.execute("SELECT id, path, hash, mtime, tur FROM files").fetchall()
    chunks = src_conn.execute(
        "SELECT id, file_id, start_line, end_line, text, tur FROM chunks ORDER BY id"
    ).fetchall()
    src_conn.close()

    texts = [row["text"] for row in chunks]
    vecs_f32 = embedder.encode_document(texts)

    dst_conn = sqlite3.connect(f32_db_path)
    dst_conn.execute("PRAGMA foreign_keys = ON;")
    dst_conn.executescript(
        """
        CREATE TABLE files (
            id INTEGER PRIMARY KEY,
            path TEXT NOT NULL UNIQUE,
            hash TEXT NOT NULL,
            mtime REAL NOT NULL,
            tur TEXT NOT NULL
        );
        CREATE TABLE chunks (
            id INTEGER PRIMARY KEY,
            file_id INTEGER NOT NULL,
            start_line INTEGER NOT NULL,
            end_line INTEGER NOT NULL,
            text TEXT NOT NULL,
            tur TEXT NOT NULL,
            vec BLOB NOT NULL,
            FOREIGN KEY (file_id) REFERENCES files(id) ON DELETE CASCADE
        );
        """
    )
    with dst_conn:
        dst_conn.executemany(
            "INSERT INTO files (id, path, hash, mtime, tur) VALUES (?, ?, ?, ?, ?)",
            [(r["id"], r["path"], r["hash"], r["mtime"], r["tur"]) for r in files],
        )
        dst_conn.executemany(
            """
            INSERT INTO chunks (id, file_id, start_line, end_line, text, tur, vec)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    r["id"],
                    r["file_id"],
                    r["start_line"],
                    r["end_line"],
                    r["text"],
                    r["tur"],
                    np.asarray(vecs_f32[idx], dtype=np.float32).tobytes(),
                )
                for idx, r in enumerate(chunks)
            ],
        )
    dst_conn.close()


def _search_float32_db(
    f32_db_path: Path,
    query_vec: np.ndarray,
    *,
    tur: str,
    k: int = 5,
) -> list[SearchResult]:
    conn = sqlite3.connect(f32_db_path)
    conn.row_factory = sqlite3.Row
    if tur == "hepsi":
        rows = conn.execute(
            """
            SELECT f.path, c.start_line, c.end_line, c.text, c.tur, c.vec
            FROM chunks AS c
            JOIN files AS f ON f.id = c.file_id
            """
        ).fetchall()
    else:
        rows = conn.execute(
            """
            SELECT f.path, c.start_line, c.end_line, c.text, c.tur, c.vec
            FROM chunks AS c
            JOIN files AS f ON f.id = c.file_id
            WHERE c.tur = ?
            """,
            (tur,),
        ).fetchall()
    conn.close()

    q = np.asarray(query_vec, dtype=np.float32).ravel()
    q_norm = float(np.linalg.norm(q))
    if q_norm > 0:
        q = q / q_norm

    matrix = np.stack(
        [np.frombuffer(r["vec"], dtype=np.float32) for r in rows], axis=0
    )
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms = np.where(norms == 0.0, 1.0, norms)
    scores = (matrix / norms) @ q

    top_idx = np.argsort(scores)[::-1][: min(k, len(rows))]
    return [
        SearchResult(
            path=rows[i]["path"],
            start_line=int(rows[i]["start_line"]),
            end_line=int(rows[i]["end_line"]),
            text=rows[i]["text"],
            tur=rows[i]["tur"],
            score=float(scores[i]),
        )
        for i in top_idx
    ]


def _recall(outcomes: list[QuestionOutcome], attr: str) -> float:
    if not outcomes:
        return 0.0
    return 100.0 * sum(1 for o in outcomes if getattr(o, attr)) / len(outcomes)


def _approx_tokens(chars: int) -> int:
    """Türkçe metin + kod için muhafazakâr yaklaşık token tahmini (~4 karakter/token)."""
    return max(1, round(chars / 4.0))


def _render_report(
    *,
    model_path: str,
    embedder: BilgeEmbedder,
    load_sec: float,
    index_sec: float,
    file_count: int,
    chunk_count: int,
    f16_outcomes: list[QuestionOutcome],
    f32_outcomes: list[QuestionOutcome],
    f16_db_bytes: int,
    f32_db_bytes: int,
    full_corpus_chars: int,
    max_score_diff: float,
) -> str:
    belge_f16 = [o for o in f16_outcomes if o.tur == "belge"]
    kod_f16 = [o for o in f16_outcomes if o.tur == "kod"]

    avg_latency_ms = sum(o.latency_ms for o in f16_outcomes) / len(f16_outcomes)
    avg_kasif_chars = sum(o.kasif_chars for o in f16_outcomes) / len(f16_outcomes)
    savings_pct = (1.0 - (avg_kasif_chars / full_corpus_chars)) * 100.0
    db_savings_pct = (1.0 - (f16_db_bytes / f32_db_bytes)) * 100.0

    lines: list[str] = [
        "# Kâşif Türkçe Değerlendirme Raporu (Faz 6)",
        "",
        "## Ortam ve Veri Seti",
        f"- **Model:** `{model_path}`",
        f"- **Cihaz / dtype / boyut:** `{embedder.resolved_device}` / `{embedder.resolved_dtype}` / `{embedder.dim}`",
        f"- **Model yükleme süresi:** {load_sec:.2f} sn",
        f"- **İndeksleme:** {file_count} dosya, {chunk_count} parça ({index_sec:.2f} sn)",
        f"- **Soru sayısı:** {len(f16_outcomes)} ({len(belge_f16)} belge, {len(kod_f16)} kod)",
        "",
        "## 1. Arama Doğruluğu ve Hız (Varsayılan `float16` Depolama)",
        "",
        "| Kategori | Soru Sayısı | Recall@1 | Recall@5 | Ort. Sorgu Süresi |",
        "| --- | ---: | ---: | ---: | ---: |",
        (
            f"| **Genel (Tümü)** | {len(f16_outcomes)} | "
            f"**{_recall(f16_outcomes, 'hit_at_1'):.1f}%** ({sum(o.hit_at_1 for o in f16_outcomes)}/{len(f16_outcomes)}) | "
            f"**{_recall(f16_outcomes, 'hit_at_5'):.1f}%** ({sum(o.hit_at_5 for o in f16_outcomes)}/{len(f16_outcomes)}) | "
            f"{avg_latency_ms:.1f} ms |"
        ),
        (
            f"| Belge (`tur=\"belge\"`) | {len(belge_f16)} | "
            f"{_recall(belge_f16, 'hit_at_1'):.1f}% ({sum(o.hit_at_1 for o in belge_f16)}/{len(belge_f16)}) | "
            f"{_recall(belge_f16, 'hit_at_5'):.1f}% ({sum(o.hit_at_5 for o in belge_f16)}/{len(belge_f16)}) | "
            f"{sum(o.latency_ms for o in belge_f16) / len(belge_f16):.1f} ms |"
        ),
        (
            f"| Kod (`tur=\"kod\"`) | {len(kod_f16)} | "
            f"{_recall(kod_f16, 'hit_at_1'):.1f}% ({sum(o.hit_at_1 for o in kod_f16)}/{len(kod_f16)}) | "
            f"{_recall(kod_f16, 'hit_at_5'):.1f}% ({sum(o.hit_at_5 for o in kod_f16)}/{len(kod_f16)}) | "
            f"{sum(o.latency_ms for o in kod_f16) / len(kod_f16):.1f} ms |"
        ),
        "",
        "## 2. `float16` vs `float32` Kıyaslaması",
        "",
        "| Depolama Biçimi | Recall@1 | Recall@5 | Veritabanı Boyutu | Maks. Skor Farkı |",
        "| --- | ---: | ---: | ---: | ---: |",
        (
            f"| `float16` (Kâşif varsayılan) | {_recall(f16_outcomes, 'hit_at_1'):.1f}% | "
            f"{_recall(f16_outcomes, 'hit_at_5'):.1f}% | {f16_db_bytes / 1024:.1f} KB | "
            f"±{max_score_diff:.5f} |"
        ),
        (
            f"| `float32` (Referans) | {_recall(f32_outcomes, 'hit_at_1'):.1f}% | "
            f"{_recall(f32_outcomes, 'hit_at_5'):.1f}% | {f32_db_bytes / 1024:.1f} KB | 0.00000 |"
        ),
        "",
        f"> Veritabanı boyutu `float16` ile **%{db_savings_pct:.1f}** daha küçüktür "
        f"({f32_db_bytes / 1024:.1f} KB → {f16_db_bytes / 1024:.1f} KB).",
        "",
        "## 3. Token / Bağlam Tasarrufu Kıyaslaması",
        "",
        "Her soru için tüm korpusun doğrudan MCP istemcisine gönderilmesi yerine "
        "`ara(k=3)` + en iyi eşleşen parça için `getir()` akışının ürettiği metin boyutu:",
        "",
        "| Yöntem | Ortalama Karakter | Yaklaşık Token (~4 kar./tok) | Azalma |",
        "| --- | ---: | ---: | ---: |",
        (
            f"| Kâşif'siz (tüm korpusu okuma) | {full_corpus_chars:,} | "
            f"~{_approx_tokens(full_corpus_chars):,} | — |"
        ),
        (
            f"| Kâşif'li (`ara(k=3)` + `getir(top-1)`) | {round(avg_kasif_chars):,} | "
            f"~{_approx_tokens(round(avg_kasif_chars)):,} | **%{savings_pct:.1f}** |"
        ),
        "",
        "## 4. Soru Bazlı Sonuçlar (`float16`)",
        "",
        "| ID | Tür | R@1 | R@5 | Skor | Süre | Beklenen | İlk Eşleşme |",
        "| --- | --- | :---: | :---: | ---: | ---: | --- | --- |",
    ]

    for o in f16_outcomes:
        r1 = "EVET" if o.hit_at_1 else "HAYIR"
        r5 = "EVET" if o.hit_at_5 else "HAYIR"
        lines.append(
            f"| {o.qid} | {o.tur} | {r1} | {r5} | {o.top1_score:.3f} | "
            f"{o.latency_ms:.1f} ms | `{o.expected_rel}` | `{o.top1_rel}` |"
        )

    lines.append("")
    return "\n".join(lines)


def run_evaluation(
    model_path: str,
    corpus_dir: Path,
    questions_path: Path,
    report_path: Path,
) -> str:
    questions: list[dict[str, Any]] = json.loads(
        questions_path.read_text(encoding="utf-8")
    )

    embedder = BilgeEmbedder(model_path, device="auto", dtype="auto")
    t0 = time.perf_counter()
    embedder.load()
    load_sec = time.perf_counter() - t0

    full_corpus_chars = _measure_full_corpus_chars(corpus_dir)

    with tempfile.TemporaryDirectory() as tmp:
        tmp_root = Path(tmp)
        f16_db = tmp_root / "eval_f16.db"
        f32_db = tmp_root / "eval_f32.db"

        with IndexStore(f16_db) as store:
            t1 = time.perf_counter()
            index_folder(
                corpus_dir,
                store,
                embedder,
                min_words=80,
                max_words=200,
                overlap_words=20,
            )
            index_sec = time.perf_counter() - t1
            file_count = store.count_files()
            chunk_count = store.count_chunks()

            _build_float32_db(f16_db, f32_db, embedder)
            f16_db_bytes = f16_db.stat().st_size
            f32_db_bytes = f32_db.stat().st_size

            # İlk sorguda CUDA ısınması için tek bir ön ısıtma çağrısı
            _ = embedder.encode_query(["ısınma sorgusu"])

            f16_outcomes: list[QuestionOutcome] = []
            f32_outcomes: list[QuestionOutcome] = []
            max_score_diff = 0.0

            for q in questions:
                qid = q["id"]
                tur = q["tur"]
                sorgu = q["sorgu"]
                expected_rel = q["hedef_dosya"]
                expected_kw = q["beklenen_anahtar"]

                ts = time.perf_counter()
                q_vec = embedder.encode_query([sorgu])[0]
                res_f16 = store.search(q_vec, tur=tur, k=5)
                latency_ms = (time.perf_counter() - ts) * 1000.0

                res_f32 = _search_float32_db(f32_db, q_vec, tur=tur, k=5)

                if res_f16 and res_f32:
                    max_score_diff = max(
                        max_score_diff, abs(res_f16[0].score - res_f32[0].score)
                    )

                ara_text = _format_ara_output(res_f16[:3], max_snippet_chars=240)
                getir_text = _read_getir_output(res_f16[0]) if res_f16 else ""
                kasif_chars = len(ara_text) + len(getir_text)

                top1_rel_f16 = (
                    _normalize_rel(res_f16[0].path, corpus_dir) if res_f16 else "-"
                )
                top1_rel_f32 = (
                    _normalize_rel(res_f32[0].path, corpus_dir) if res_f32 else "-"
                )

                f16_outcomes.append(
                    QuestionOutcome(
                        qid=qid,
                        tur=tur,
                        sorgu=sorgu,
                        expected_rel=expected_rel,
                        hit_at_1=bool(res_f16)
                        and _is_hit(res_f16[0], expected_rel, expected_kw, corpus_dir),
                        hit_at_5=any(
                            _is_hit(r, expected_rel, expected_kw, corpus_dir)
                            for r in res_f16
                        ),
                        top1_rel=top1_rel_f16,
                        top1_score=res_f16[0].score if res_f16 else 0.0,
                        latency_ms=latency_ms,
                        kasif_chars=kasif_chars,
                    )
                )
                f32_outcomes.append(
                    QuestionOutcome(
                        qid=qid,
                        tur=tur,
                        sorgu=sorgu,
                        expected_rel=expected_rel,
                        hit_at_1=bool(res_f32)
                        and _is_hit(res_f32[0], expected_rel, expected_kw, corpus_dir),
                        hit_at_5=any(
                            _is_hit(r, expected_rel, expected_kw, corpus_dir)
                            for r in res_f32
                        ),
                        top1_rel=top1_rel_f32,
                        top1_score=res_f32[0].score if res_f32 else 0.0,
                        latency_ms=latency_ms,
                        kasif_chars=kasif_chars,
                    )
                )

    report_md = _render_report(
        model_path=model_path,
        embedder=embedder,
        load_sec=load_sec,
        index_sec=index_sec,
        file_count=file_count,
        chunk_count=chunk_count,
        f16_outcomes=f16_outcomes,
        f32_outcomes=f32_outcomes,
        f16_db_bytes=f16_db_bytes,
        f32_db_bytes=f32_db_bytes,
        full_corpus_chars=full_corpus_chars,
        max_score_diff=max_score_diff,
    )
    report_path.write_text(report_md, encoding="utf-8")
    return report_md


def main() -> None:
    parser = argparse.ArgumentParser(description="Kâşif Türkçe değerlendirme betiği")
    parser.add_argument("--model", default=DEFAULT_MODEL_PATH)
    parser.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS_DIR)
    parser.add_argument("--questions", type=Path, default=DEFAULT_QUESTIONS_PATH)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT_PATH)
    args = parser.parse_args()

    report = run_evaluation(
        model_path=args.model,
        corpus_dir=args.corpus,
        questions_path=args.questions,
        report_path=args.report,
    )
    print(report)


if __name__ == "__main__":
    main()
