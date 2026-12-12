"""IndexStore, indexer ve FakeEmbedder ile uçtan uca arama testleri."""

from pathlib import Path
import sqlite3

import numpy as np
import pytest

from kasif.chunkers.belge import TextChunk
from kasif.embed import FakeEmbedder
from kasif.indexer import ara, index_folder
from kasif.store import IndexStore


def test_store_float16_storage_and_cascade_delete(tmp_path: Path) -> None:
    db_path = tmp_path / "index.db"
    embedder = FakeEmbedder(dim=64)
    chunks = [
        TextChunk(start_line=1, end_line=3, text="Kira artış sınırı düzenlemesi"),
        TextChunk(start_line=5, end_line=8, text="Tahliye taahhütnamesi şartları"),
    ]
    vecs = embedder.encode_document([c.text for c in chunks])

    with IndexStore(db_path) as store:
        store.upsert_file(
            path="/belgeler/kira.md",
            file_hash="abc123",
            mtime=100.0,
            tur="belge",
            chunks=chunks,
            vectors=vecs,
        )
        assert store.count_files() == 1
        assert store.count_chunks() == 2

        # Vektörler float16 BLOB olarak saklanır (64 * 2 byte = 128 byte).
        raw_conn = sqlite3.connect(db_path)
        blob = raw_conn.execute("SELECT vec FROM chunks LIMIT 1").fetchone()[0]
        raw_conn.close()
        assert len(blob) == 64 * 2

        # Dosya silinince chunks kayıtları ON DELETE CASCADE ile temizlenir.
        assert store.delete_file("/belgeler/kira.md") is True
        assert store.count_files() == 0
        assert store.count_chunks() == 0


def test_store_search_filters_by_tur() -> None:
    embedder = FakeEmbedder(dim=128)
    doc_chunk = [TextChunk(1, 2, "Kira hesaplama rehberi")]
    code_chunk = [TextChunk(10, 20, "def kira_hesapla(): return 100")]

    with IndexStore(":memory:") as store:
        store.upsert_file(
            path="rehber.md",
            file_hash="h1",
            mtime=1.0,
            tur="belge",
            chunks=doc_chunk,
            vectors=embedder.encode_document([doc_chunk[0].text]),
        )
        store.upsert_file(
            path="hesap.py",
            file_hash="h2",
            mtime=1.0,
            tur="kod",
            chunks=code_chunk,
            vectors=embedder.encode_document([code_chunk[0].text]),
        )

        q = embedder.encode_query(["kira"])[0]
        all_results = store.search(q, tur="hepsi", k=5)
        doc_results = store.search(q, tur="belge", k=5)
        code_results = store.search(q, tur="kod", k=5)

        assert len(all_results) == 2
        assert [r.tur for r in doc_results] == ["belge"]
        assert [r.tur for r in code_results] == ["kod"]

        with pytest.raises(ValueError):
            store.search(q, tur="gecersiz")


def test_indexer_incremental_update_and_delete_cleanup(tmp_path: Path) -> None:
    docs_dir = tmp_path / "belgeler"
    docs_dir.mkdir()
    (docs_dir / ".git").mkdir()
    (docs_dir / ".git" / "ignored.md").write_text("Gizli dosya", encoding="utf-8")

    kira_file = docs_dir / "kira.md"
    izin_file = docs_dir / "izin.txt"
    other_file = docs_dir / "resim.png"

    kira_file.write_text("# Kira\n\nKonut kira artış sınırı uygulanır.\n", encoding="utf-8")
    izin_file.write_text("Yıllık izin süresi kıdeme göre belirlenir.\n", encoding="utf-8")
    other_file.write_bytes(b"\x89PNG")

    embedder = FakeEmbedder(dim=128)
    with IndexStore(tmp_path / "kasif.db") as store:
        # 1. İlk indeksleme: 2 belge eklenir, .png ve .git atlanır.
        stats1 = index_folder(docs_dir, store, embedder)
        assert stats1.added == 2
        assert stats1.updated == 0
        assert stats1.unchanged == 0
        assert stats1.deleted == 0
        assert store.count_files() == 2

        # 2. Değişiklik olmadan tekrar çalıştırma: ikisi de unchanged.
        stats2 = index_folder(docs_dir, store, embedder)
        assert stats2.added == 0
        assert stats2.updated == 0
        assert stats2.unchanged == 2
        assert stats2.deleted == 0

        # 3. Bir dosya değiştirilir, bir dosya silinir.
        kira_file.write_text(
            "# Kira Güncel\n\nYeni kira artış oranı TÜFE ortalamasına göre hesaplanır.\n",
            encoding="utf-8",
        )
        izin_file.unlink()

        stats3 = index_folder(docs_dir, store, embedder)
        assert stats3.added == 0
        assert stats3.updated == 1
        assert stats3.unchanged == 0
        assert stats3.deleted == 1
        assert store.count_files() == 1
        assert store.count_chunks() == 1

        # Silinen dosyanın içeriği aramada gelmez, güncellenen içerik gelir.
        results = ara("TÜFE kira artış oranı", store, embedder, k=5)
        assert len(results) == 1
        assert results[0].path == str(kira_file.resolve())
        assert "TÜFE" in results[0].text


def test_end_to_end_turkish_search_with_fake_embedder(tmp_path: Path) -> None:
    docs_dir = tmp_path / "arsiv"
    docs_dir.mkdir()

    kira_doc = docs_dir / "kira_sozlesmesi.md"
    kira_doc.write_text(
        "# Konut Kira Sözleşmesi\n\n"
        "Kira artış sınırı her yıl sözleşme yenileme tarihinde belirlenir.\n"
        "Kiracı ve ev sahibi yazılı bildirim yapmalıdır.\n",
        encoding="utf-8",
    )
    tarif_doc = docs_dir / "tarifler.txt"
    tarif_doc.write_text(
        "Mercimek çorbası için kırmızı mercimek, soğan ve havuç haşlanır.\n",
        encoding="utf-8",
    )
    ihbar_doc = docs_dir / "is_hukuku.md"
    ihbar_doc.write_text(
        "# İhbar Süreleri\n\n"
        "İş sözleşmesinin feshinde bildirim süreleri çalışma süresine bağlıdır.\n",
        encoding="utf-8",
    )

    embedder = FakeEmbedder(dim=256)
    with IndexStore(tmp_path / "index.db") as store:
        stats = index_folder(docs_dir, store, embedder)
        assert stats.added == 3

        results = ara("kira artış sınırı", store, embedder, tur="belge", k=2)
        assert len(results) == 2
        assert results[0].path == str(kira_doc.resolve())
        assert results[0].start_line == 1
        assert results[0].end_line == 4
        assert results[0].score > results[1].score
