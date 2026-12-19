"""Resim/slayt ağırlıklı PDF OCR, pdf_images çıkarımı, migrasyon ve Görsel Arama testleri."""

from __future__ import annotations

import io
from pathlib import Path
import sqlite3

from fastapi.testclient import TestClient
import numpy as np
from PIL import Image, ImageDraw
import pypdf

from kasif.api import create_api_app
from kasif.embed import FakeEmbedder
from kasif.indexer import ara, search_images, sync_targets
from kasif.ocr import FakeImageOCR
from kasif.providers.registry import ProviderRegistry
from kasif.store import IndexStore
from kasif.vision import VISION_EMBEDDING_DIM, FakeVisionEmbedder


def _make_patterned_image(
    size: tuple[int, int] = (360, 260),
    accent: tuple[int, int, int] = (37, 94, 138),
) -> Image.Image:
    """Tek renk olmayan, anlamlı görsel filtresinden (>=150x150) geçen örnek slayt/grafik üretir."""
    img = Image.new("RGB", size, (248, 250, 252))
    draw = ImageDraw.Draw(img)
    w, h = size
    # Sütun grafiği benzeri şekiller çiz
    draw.rectangle([20, 20, w - 20, h - 20], outline=accent, width=3)
    draw.rectangle([50, h - 130, 100, h - 30], fill=accent)
    draw.rectangle([130, h - 180, 180, h - 30], fill=(16, 140, 110))
    draw.rectangle([210, h - 100, 260, h - 30], fill=(220, 120, 40))
    draw.text((40, 36), "AUROC 0.94 AUPRC 0.89", fill=(20, 30, 40))
    return img


def _create_image_only_pdf(pdf_path: Path, page_images: list[Image.Image]) -> Path:
    """pypdf'in 0 karakter metin çıkardığı, tamamen görsel/slayt sayfalarından oluşan PDF üretir."""
    writer = pypdf.PdfWriter()
    for img in page_images:
        buf = io.BytesIO()
        img.convert("RGB").save(buf, format="PDF")
        buf.seek(0)
        reader = pypdf.PdfReader(buf)
        writer.add_page(reader.pages[0])
    with pdf_path.open("wb") as handle:
        writer.write(handle)
    return pdf_path


def test_pdf_ocr_indexes_textless_slide_into_chunks_and_visual_search(tmp_path: Path) -> None:
    docs_dir = tmp_path / "belgeler"
    docs_dir.mkdir()
    db_path = tmp_path / "veri" / "index.db"

    slide1 = _make_patterned_image((420, 300), (37, 94, 138))
    slide2 = _make_patterned_image((420, 300), (180, 70, 50))
    pdf_path = _create_image_only_pdf(docs_dir / "sunum_slaytlari.pdf", [slide1, slide2])

    # Doğrula: pypdf doğrudan 0 karakter metin çıkarır (resim/slayt PDF)
    raw_reader = pypdf.PdfReader(str(pdf_path))
    assert (raw_reader.pages[0].extract_text() or "").strip() == ""

    text_embedder = FakeEmbedder(dim=128)
    vision_embedder = FakeVisionEmbedder(dim=VISION_EMBEDDING_DIM)
    fake_ocr = FakeImageOCR(
        {
            "sunum_slaytlari.pdf:page_1": "Mikrodenetleyici EXTI_PR Kesme Diyagramı ve Mimari Özeti",
            "sunum_slaytlari.pdf:page_2": "Model Başarımı AUROC 0.94 AUPRC 0.89 Karşılaştırma Grafiği",
            "page_1_img_1.jpg": "Mikrodenetleyici EXTI_PR Kesme Diyagramı ve Mimari Özeti",
            "page_2_img_1.jpg": "Model Başarımı AUROC 0.94 AUPRC 0.89 Karşılaştırma Grafiği",
        }
    )

    with IndexStore(db_path) as store:
        # 1. İlk indeksleme: hem OCR ile chunks dolmalı hem pdf_images çıkarılıp Görsel Arama'ya girmeli
        stats1 = sync_targets(
            [docs_dir],
            store,
            text_embedder,
            vision_embedder=vision_embedder,
            ocr=fake_ocr,
        )
        assert stats1.added == 1
        assert stats1.chunks_indexed >= 1
        assert stats1.images_indexed == 2
        assert store.count_image_embeddings() == 2

        # Metin RAG (chunks) içinde OCR'dan gelen slayt metni aranabilir olmalı!
        text_hits = ara("EXTI_PR kesme diyagramı", store, text_embedder, k=3)
        assert len(text_hits) >= 1
        assert text_hits[0].path == str(pdf_path.resolve())
        assert "EXTI_PR" in text_hits[0].text

        # Görsel dosyalar pdf_images/<hash>/page_<sayfa>_img_<no>.jpg altında kaydedilmeli
        records = store.get_image_embeddings()
        assert len(records) == 2
        for rec in records.values():
            img_p = Path(rec.path)
            assert img_p.exists()
            assert store.pdf_images_dir is not None
            assert img_p.is_relative_to(store.pdf_images_dir)
            assert rec.source_pdf == str(pdf_path.resolve())
            assert rec.page_number in (1, 2)

        # Hibrit Görsel Arama sonucu source_pdf ve page_number ile dönmeli
        img_hits = search_images(
            "AUROC AUPRC",
            store,
            text_embedder,
            vision_embedder,
            k=5,
        )
        assert len(img_hits) == 2
        assert img_hits[0].source_pdf == str(pdf_path.resolve())
        assert img_hits[0].page_number == 2
        assert img_hits[0].match_source in ("metin", "hibrit")
        assert "AUROC" in img_hits[0].ocr_snippet

        # 2. Değişiklik yokken yeniden indeksleme: SigLIP tekrar çağrılmaz
        calls_before = len(vision_embedder.encode_images_calls)
        stats2 = sync_targets(
            [docs_dir],
            store,
            text_embedder,
            vision_embedder=vision_embedder,
            ocr=fake_ocr,
        )
        assert stats2.unchanged == 1
        assert stats2.images_indexed == 0
        assert stats2.images_unchanged == 2
        assert len(vision_embedder.encode_images_calls) == calls_before

        # 3. PDF silinince hem image_embeddings kayıtları hem pdf_images disk önbelleği temizlenir
        cached_files = [Path(p) for p in records.keys()]
        pdf_path.unlink()
        stats3 = sync_targets(
            [docs_dir],
            store,
            text_embedder,
            vision_embedder=vision_embedder,
            ocr=fake_ocr,
        )
        assert stats3.deleted == 1
        assert store.count_image_embeddings() == 0
        for cached in cached_files:
            assert not cached.exists()


def test_store_migrates_legacy_image_embeddings_with_source_pdf_and_page_number(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "eski.db"
    raw = sqlite3.connect(db_path)
    raw.execute(
        """
        CREATE TABLE image_embeddings (
            path TEXT PRIMARY KEY,
            mtime REAL NOT NULL,
            size INTEGER NOT NULL,
            embedding BLOB NOT NULL,
            width INTEGER NOT NULL,
            height INTEGER NOT NULL,
            ocr_text TEXT
        )
        """
    )
    vec = np.ones(VISION_EMBEDDING_DIM, dtype=np.float32)
    raw.execute(
        "INSERT INTO image_embeddings VALUES (?, ?, ?, ?, ?, ?, ?)",
        ("/foto/ornek.jpg", 10.0, 1234, vec.tobytes(), 800, 600, "test"),
    )
    raw.commit()
    raw.close()

    with IndexStore(db_path) as store:
        rec = store.get_image_embedding("/foto/ornek.jpg")
        assert rec is not None
        assert rec.source_pdf is None
        assert rec.page_number is None


def test_api_search_images_returns_source_pdf_page_number_and_thumbnail(
    tmp_path: Path,
) -> None:
    docs_dir = tmp_path / "arsiv"
    docs_dir.mkdir()
    pdf_path = _create_image_only_pdf(
        docs_dir / "ders_notlari.pdf",
        [_make_patterned_image((400, 280), (40, 100, 180))],
    )

    cfg = tmp_path / "kasif.toml"
    db = tmp_path / "index.db"
    cfg.write_text(
        f'[index]\nfolders = ["{docs_dir.as_posix()}"]\ndb = "{db.as_posix()}"\n',
        encoding="utf-8",
    )

    fake_ocr = FakeImageOCR(
        {
            "ders_notlari.pdf:page_1": "OAuth2 Yetkilendirme Mimari Şeması",
            "page_1_img_1.jpg": "OAuth2 Yetkilendirme Mimari Şeması",
        }
    )

    app = create_api_app(
        cfg,
        registry=ProviderRegistry(which_fn=lambda _: None),
        embedder=FakeEmbedder(dim=128),
        vision_embedder=FakeVisionEmbedder(dim=VISION_EMBEDDING_DIM),
        ocr=fake_ocr,
    )

    with TestClient(app) as client:
        reindex = client.post("/api/reindex")
        assert reindex.status_code == 200

        search = client.post("/api/search/images", json={"query": "OAuth2 şeması", "k": 5})
        assert search.status_code == 200
        results = search.json()["results"]
        assert len(results) == 1
        hit = results[0]
        assert hit["source_pdf"] == str(pdf_path.resolve())
        assert hit["page_number"] == 1
        assert hit["match_source"] in ("metin", "hibrit")
        assert "OAuth2" in hit["ocr_snippet"]

        # PDF görsel önizlemesi güvenli thumbnail uç noktasından servis edilir
        thumb = client.get("/api/image-thumbnail", params={"path": hit["path"]})
        assert thumb.status_code == 200
        assert thumb.headers["content-type"].startswith("image/jpeg")


def _build_text_plus_embedded_image_pdf(
    pdf_path: Path, page_text: str, embedded_img: Image.Image
) -> Path:
    """80+ karakter normal metin + gömülü görsel içeren tek sayfalı geçerli PDF oluşturur."""
    escaped = page_text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    stream = f"BT /F1 12 Tf 40 740 Td ({escaped}) Tj ET".encode("latin-1")
    objects = [
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        b"<< /Type /Pages /Kids [4 0 R] /Count 1 >>",
        b"<< /Length " + str(len(stream)).encode("ascii") + b" >>\nstream\n" + stream + b"\nendstream",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
        b"/Resources << /Font << /F1 1 0 R >> >> /Contents 3 0 R >>",
        b"<< /Type /Catalog /Pages 2 0 R >>",
    ]
    buf = io.BytesIO()
    buf.write(b"%PDF-1.4\n")
    offsets = [0]
    for obj_id, body in enumerate(objects, start=1):
        offsets.append(buf.tell())
        buf.write(f"{obj_id} 0 obj\n".encode("ascii"))
        buf.write(body)
        buf.write(b"\nendobj\n")
    xref_pos = buf.tell()
    buf.write(f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode("ascii"))
    for off in offsets[1:]:
        buf.write(f"{off:010d} 00000 n \n".encode("ascii"))
    buf.write(
        f"trailer\n<< /Size {len(objects) + 1} /Root 5 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode(
            "ascii"
        )
    )

    text_reader = pypdf.PdfReader(io.BytesIO(buf.getvalue()))
    img_buf = io.BytesIO()
    embedded_img.convert("RGB").save(img_buf, format="PDF")
    img_buf.seek(0)
    img_reader = pypdf.PdfReader(img_buf)

    writer = pypdf.PdfWriter(clone_from=text_reader)
    writer.pages[0].merge_page(img_reader.pages[0])
    with pdf_path.open("wb") as handle:
        writer.write(handle)
    return pdf_path


def test_pdf_embedded_image_ocr_added_to_chunks_on_rich_text_page_without_duplicate_ocr(
    tmp_path: Path,
) -> None:
    docs_dir = tmp_path / "dersler"
    docs_dir.mkdir()
    db_path = tmp_path / "index.db"

    long_page_text = (
        "Gomulu Sistemler Hafta 5: Harici kesme kontrolcusu ve donanim kesmeleri "
        "icin temel yapilandirma adimlari, oncelik gruplari ve yazmac ozeti bu slaytta yer alir."
    )
    assert len("".join(long_page_text.split())) >= 80

    embedded_screenshot = _make_patterned_image((380, 240), (30, 90, 170))
    pdf_path = _build_text_plus_embedded_image_pdf(
        docs_dir / "gomulu_slayt.pdf",
        long_page_text,
        embedded_screenshot,
    )

    # Doğrula: pypdf 80+ karakter normal metin çıkarır (düşük metinli sayfa DEĞİL)
    extracted_raw = (pypdf.PdfReader(str(pdf_path)).pages[0].extract_text() or "").strip()
    assert len("".join(extracted_raw.split())) >= 80

    text_embedder = FakeEmbedder(dim=128)
    vision_embedder = FakeVisionEmbedder(dim=VISION_EMBEDDING_DIM)
    fake_ocr = FakeImageOCR(
        {
            "page_1_img_1.jpg": "EXTI_PR = 0x00000010; NVIC_EnableIRQ(EXTI4_IRQn);",
        }
    )

    with IndexStore(db_path) as store:
        stats = sync_targets(
            [docs_dir],
            store,
            text_embedder,
            vision_embedder=vision_embedder,
            ocr=fake_ocr,
        )
        assert stats.added == 1
        assert stats.chunks_indexed >= 1
        assert stats.images_indexed == 1

        # 1. Gömülü görseldeki kod/yazmaç metni Sohbet RAG chunks tablosuna girmiş olmalı!
        all_chunk_texts = store.get_all_chunk_texts()
        assert any("EXTI_PR" in txt and "NVIC_EnableIRQ" in txt for txt in all_chunk_texts)

        rag_hits = ara("NVIC_EnableIRQ EXTI_PR", store, text_embedder, k=3)
        assert len(rag_hits) >= 1
        assert rag_hits[0].path == str(pdf_path.resolve())
        assert "NVIC_EnableIRQ" in rag_hits[0].text

        # 2. Aynı OCR metni Görsel Arama (image_embeddings + image_ocr_fts) içinde de aranabilir olmalı!
        img_hits = search_images(
            "NVIC_EnableIRQ",
            store,
            text_embedder,
            vision_embedder,
            k=3,
        )
        assert len(img_hits) == 1
        assert img_hits[0].source_pdf == str(pdf_path.resolve())
        assert img_hits[0].page_number == 1
        assert "NVIC_EnableIRQ" in img_hits[0].ocr_snippet

        # 3. Performans: aynı görsel için OCR yalnızca 1 kez çalıştırılmış olmalı (çift OCR yok!)
        assert len(fake_ocr.calls) == 1

