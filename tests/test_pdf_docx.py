"""PDF ve Word (.docx) parçalama, görsel ayıklama, MCP ImageContent ve temizlik testleri."""

from __future__ import annotations

import asyncio
import base64
import io
from pathlib import Path

import docx
from mcp.types import ImageContent, TextContent
from PIL import Image
import pypdf
import pytest

from kasif.chunkers.pdf_docx import (
    OptionalDependencyError,
    extract_docx,
    extract_pdf,
)
from kasif.config import ChunkConfig, IndexConfig, KasifConfig, SearchConfig
from kasif.embed import FakeEmbedder
from kasif.indexer import index_folder
from kasif.server import KasifService, create_server
from kasif.store import IndexStore


def _create_sample_png(
    path: Path,
    color: tuple[int, int, int] = (40, 120, 200),
    size: tuple[int, int] = (160, 160),
    *,
    solid: bool = False,
) -> Path:
    img = Image.new("RGB", size, color=color)
    if not solid:
        pixels = img.load()
        w, h = size
        for y in range(h):
            for x in range(w):
                pixels[x, y] = (
                    (color[0] + (x * 7 + y * 3)) % 256,
                    (color[1] + (x * 5 + y * 11)) % 256,
                    (color[2] + (x * 13 + y * 2)) % 256,
                )
    img.save(path, format="PNG")
    return path


def _build_minimal_text_pdf(pages_text: list[str]) -> bytes:
    """Saf PDF 1.4 baytları ile metin içeren çok sayfalı geçerli PDF üretir."""
    objects: list[bytes] = []

    def add_obj(body: bytes) -> int:
        objects.append(body)
        return len(objects)

    font_id = add_obj(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    pages_id = add_obj(b"")  # yer tutucu
    page_ids: list[int] = []

    for text in pages_text:
        escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        stream = f"BT /F1 12 Tf 50 720 Td ({escaped}) Tj ET".encode("latin-1")
        content_id = add_obj(
            f"<< /Length {len(stream)} >>\nstream\n".encode("ascii")
            + stream
            + b"\nendstream"
        )
        page_id = add_obj(
            f"<< /Type /Page /Parent {pages_id} 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 {font_id} 0 R >> >> "
            f"/Contents {content_id} 0 R >>".encode("ascii")
        )
        page_ids.append(page_id)

    kids = " ".join(f"{pid} 0 R" for pid in page_ids)
    objects[pages_id - 1] = (
        f"<< /Type /Pages /Kids [{kids}] /Count {len(page_ids)} >>".encode("ascii")
    )
    catalog_id = add_obj(f"<< /Type /Catalog /Pages {pages_id} 0 R >>".encode("ascii"))

    buf = io.BytesIO()
    buf.write(b"%PDF-1.4\n")
    offsets: list[int] = [0]
    for obj_id, body in enumerate(objects, start=1):
        offsets.append(buf.tell())
        buf.write(f"{obj_id} 0 obj\n".encode("ascii"))
        buf.write(body)
        buf.write(b"\nendobj\n")

    xref_pos = buf.tell()
    buf.write(f"xref\n0 {len(objects) + 1}\n".encode("ascii"))
    buf.write(b"0000000000 65535 f \n")
    for offset in offsets[1:]:
        buf.write(f"{offset:010d} 00000 n \n".encode("ascii"))
    buf.write(
        f"trailer\n<< /Size {len(objects) + 1} /Root {catalog_id} 0 R >>\n"
        f"startxref\n{xref_pos}\n%%EOF\n".encode("ascii")
    )
    return buf.getvalue()


def _create_sample_pdf_with_image(pdf_path: Path, png_path: Path) -> Path:
    """Sayfa 1'de metin + gömülü görsel, Sayfa 2'de metin içeren PDF oluşturur."""
    text_pdf_bytes = _build_minimal_text_pdf(
        [
            "Kira sozlesmesi artis orani raporu ve grafik ozeti",
            "Ikinci sayfa yasal bildirim ve tahliye sartlari aciklamasi",
        ]
    )
    text_reader = pypdf.PdfReader(io.BytesIO(text_pdf_bytes))

    img_pdf_buf = io.BytesIO()
    Image.open(png_path).save(img_pdf_buf, format="PDF")
    img_pdf_buf.seek(0)
    img_reader = pypdf.PdfReader(img_pdf_buf)

    writer = pypdf.PdfWriter(clone_from=text_reader)
    writer.pages[0].merge_page(img_reader.pages[0])

    with pdf_path.open("wb") as handle:
        writer.write(handle)
    return pdf_path


def _create_sample_docx(docx_path: Path, png_path: Path | None = None) -> Path:
    document = docx.Document()
    document.add_heading("Yillik Finansal Ozet", level=1)
    document.add_paragraph(
        "Gelir tablosu ve kira artis siniri degerlendirmesi asagida sunulmustur."
    )
    if png_path is not None:
        para = document.add_paragraph("Grafik 1: Yillik artis dagilimi")
        para.add_run().add_picture(str(png_path))
    document.add_heading("Sonuc Bolumu", level=2)
    document.add_paragraph("Tum kayitlar yerel veritabaninda saklanir.")
    document.save(str(docx_path))
    return docx_path


def test_extract_pdf_pages_and_embedded_image(tmp_path: Path) -> None:
    png = _create_sample_png(tmp_path / "tablo.png")
    pdf_path = _create_sample_pdf_with_image(tmp_path / "rapor.pdf", png)
    cache_dir = tmp_path / ".kasif_images"

    extracted = extract_pdf(
        pdf_path,
        image_cache_dir=cache_dir,
        file_key="pdfhash1234567890",
        min_words=5,
        max_words=10,
        overlap_words=2,
    )

    assert len(extracted.chunks) >= 2
    assert extracted.chunks[0].start_line == 1
    assert extracted.chunks[-1].end_line == 2
    assert len(extracted.images) == 1
    assert extracted.images[0].position == 1
    assert extracted.images[0].mime_type in ("image/png", "image/jpeg")
    assert Path(extracted.images[0].image_path).exists()


def test_extract_docx_headings_paragraphs_and_embedded_image(tmp_path: Path) -> None:
    png = _create_sample_png(tmp_path / "grafik.png", color=(180, 60, 60))
    docx_path = _create_sample_docx(tmp_path / "ozet.docx", png_path=png)
    cache_dir = tmp_path / ".kasif_images"

    extracted = extract_docx(
        docx_path,
        image_cache_dir=cache_dir,
        file_key="docxhash1234567890",
        min_words=5,
        max_words=20,
        overlap_words=3,
    )

    assert len(extracted.chunks) >= 2
    assert extracted.chunks[0].start_line == 1
    assert any("Sonuc Bolumu" in c.text for c in extracted.chunks)
    assert len(extracted.images) == 1
    assert extracted.images[0].position == 3
    assert extracted.images[0].mime_type == "image/png"
    assert Path(extracted.images[0].image_path).exists()


def test_pdf_docx_end_to_end_images_mcp_and_cleanup(tmp_path: Path) -> None:
    docs_dir = tmp_path / "belgeler"
    docs_dir.mkdir()
    assets_dir = tmp_path / "assets"
    assets_dir.mkdir()

    png1 = _create_sample_png(assets_dir / "pdf_img.png", color=(10, 200, 50))
    png2 = _create_sample_png(assets_dir / "docx_img.png", color=(200, 100, 10))
    pdf_file = _create_sample_pdf_with_image(docs_dir / "kira_raporu.pdf", png1)
    docx_file = _create_sample_docx(docs_dir / "finans.docx", png_path=png2)

    db_path = tmp_path / "veri" / "kasif.db"
    config = KasifConfig(
        index=IndexConfig(folders=(docs_dir,), db=db_path),
        chunk=ChunkConfig(min_words=50, max_words=200, overlap_words=10),
        search=SearchConfig(default_k=5, max_snippet_chars=200),
    )

    with IndexStore(db_path) as store:
        service = KasifService(config=config, store=store, embedder=FakeEmbedder(dim=128))
        server = create_server(service)

        # 1. İlk indeksleme: PDF ve DOCX parçalanır, gömülü görseller .kasif_images altına çıkarılır.
        summary = service.guncelle()
        assert "2 eklendi" in summary
        assert "2 görsel çıkarıldı" in summary
        assert store.count_files() == 2
        assert store.count_images() == 2

        pdf_imgs = store.get_images_for_range(str(pdf_file.resolve()), 1, 2)
        docx_imgs = store.get_images_for_range(str(docx_file.resolve()), 1, 5)
        assert len(pdf_imgs) == 1
        assert len(docx_imgs) == 1
        pdf_cached_path = Path(pdf_imgs[0].image_path)
        docx_cached_path = Path(docx_imgs[0].image_path)
        assert pdf_cached_path.exists()
        assert docx_cached_path.exists()
        assert pdf_cached_path.is_relative_to(db_path.parent / ".kasif_images")

        # 2. ara() çıktısında görsel bilgisi yer alır.
        ara_out = service.ara("kira sozlesmesi artis orani", k=2)
        assert "görsel: 1 adet" in ara_out

        # 3. getir(..., gorsel_dahil=False) düz metin döndürür.
        pdf_text = service.getir(str(pdf_file), 1, 1, gorsel_dahil=False)
        assert isinstance(pdf_text, str)
        assert "Sayfa 1" in pdf_text
        assert "Kira sozlesmesi" in pdf_text

        # 4. getir(..., gorsel_dahil=True) MCP TextContent + base64 ImageContent döndürür.
        blocks = service.getir(str(docx_file), 1, 5, gorsel_dahil=True)
        assert isinstance(blocks, list)
        assert isinstance(blocks[0], TextContent)
        assert "Yillik Finansal Ozet" in blocks[0].text
        assert len(blocks) == 2
        assert isinstance(blocks[1], ImageContent)
        assert blocks[1].mime_type == "image/png"
        raw_bytes = base64.b64decode(blocks[1].data)
        assert raw_bytes.startswith(b"\x89PNG\r\n\x1a\n")

        # 5. MCPServer.call_tool üzerinden ImageContent serileştirmesi doğrulanır.
        mcp_result = asyncio.run(
            server.call_tool(
                "getir",
                {
                    "dosya": str(pdf_file),
                    "baslangic": 1,
                    "bitis": 1,
                    "gorsel_dahil": True,
                },
            )
        )
        assert mcp_result.is_error is False
        assert any(isinstance(c, TextContent) for c in mcp_result.content)
        assert any(isinstance(c, ImageContent) for c in mcp_result.content)

        # 6. DOCX görselsiz güncellenince eski önbellek görseli diskten ve DB'den temizlenir.
        _create_sample_docx(docx_file, png_path=None)
        update_summary = service.guncelle()
        assert "1 güncellendi" in update_summary
        assert store.count_images() == 1
        assert not docx_cached_path.exists()

        # 7. PDF silinince ON DELETE CASCADE + diskteki önbellek görseli temizlenir.
        pdf_file.unlink()
        del_summary = service.guncelle()
        assert "1 silindi" in del_summary
        assert store.count_files() == 1
        assert store.count_images() == 0
        assert not pdf_cached_path.exists()


def test_indexer_warns_and_skips_pdf_when_optional_dependency_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    docs_dir = tmp_path / "karisik"
    docs_dir.mkdir()
    (docs_dir / "not.md").write_text("# Not\n\nMerhaba dünya.\n", encoding="utf-8")
    (docs_dir / "eksik.pdf").write_bytes(b"%PDF-1.4 dummy")

    def fake_extract_pdf(*_: object, **__: object) -> object:
        raise OptionalDependencyError(
            "PDF desteği için [pdf] bağımlılıklarını kurun: `pip install kasif[pdf]` (pypdf eksik)."
        )

    monkeypatch.setattr("kasif.indexer.extract_pdf", fake_extract_pdf)

    embedder = FakeEmbedder(dim=64)
    with IndexStore(tmp_path / "index.db") as store:
        with pytest.warns(UserWarning, match="eksik.pdf atlandı"):
            stats = index_folder(docs_dir, store, embedder)

        assert stats.added == 1
        assert stats.skipped == 1
        assert len(stats.warnings) == 1
        assert "pypdf eksik" in stats.warnings[0]
        assert store.count_files() == 1


def test_docx_table_extracted_as_markdown_in_order_and_searchable(
    tmp_path: Path,
) -> None:
    docs_dir = tmp_path / "belgeler"
    docs_dir.mkdir()
    docx_file = docs_dir / "tarife.docx"

    document = docx.Document()
    document.add_heading("Kira Artış Tablosu", level=1)
    document.add_paragraph("Yıllara göre üst sınır oranları aşağıdadır:")
    table = document.add_table(rows=3, cols=3)
    table_data = [
        ["Yıl", "Gösterge", "Oran"],
        ["2025", "TÜFE", "%45"],
        ["2026", "TÜFE", "%32"],
    ]
    for r_idx, row_vals in enumerate(table_data):
        for c_idx, val in enumerate(row_vals):
            table.cell(r_idx, c_idx).text = val
    document.add_paragraph("Not: Oranlar yıllık ortalama baz alınarak hesaplanır.")
    document.save(str(docx_file))

    extracted = extract_docx(docx_file, min_words=5, max_words=200, overlap_words=5)
    assert len(extracted.chunks) == 1
    chunk = extracted.chunks[0]
    assert chunk.start_line == 1
    assert chunk.end_line == 4
    assert "| Yıl | Gösterge | Oran |" in chunk.text
    assert "| --- | --- | --- |" in chunk.text
    assert "| 2026 | TÜFE | %32 |" in chunk.text
    # Belge sırası korunur: giriş paragrafı tablodan önce, not tablodan sonra gelir.
    assert (
        chunk.text.index("aşağıdadır:")
        < chunk.text.index("| Yıl | Gösterge | Oran |")
        < chunk.text.index("Not: Oranlar")
    )

    config = KasifConfig(
        index=IndexConfig(folders=(docs_dir,), db=tmp_path / "tablo.db"),
        chunk=ChunkConfig(min_words=50, max_words=300, overlap_words=10),
        search=SearchConfig(default_k=3, max_snippet_chars=300),
    )
    with IndexStore(config.index.db) as store:
        service = KasifService(config=config, store=store, embedder=FakeEmbedder(dim=128))
        service.guncelle()

        ara_out = service.ara("2026 TÜFE oranı tablosu", tur="belge", k=1)
        assert "tarife.docx" in ara_out
        assert "| 2026 | TÜFE | %32 |" in ara_out

        getir_out = service.getir(str(docx_file), 3, 3)
        assert isinstance(getir_out, str)
        assert "| Yıl | Gösterge | Oran |" in getir_out
        assert "| 2025 | TÜFE | %45 |" in getir_out


def test_pdf_filters_small_solid_images_and_deduplicates_repeated_ones(
    tmp_path: Path,
) -> None:
    tiny_icon = _create_sample_png(tmp_path / "tiny.png", size=(48, 48))
    solid_mask = _create_sample_png(
        tmp_path / "solid.png", color=(255, 255, 255), size=(180, 180), solid=True
    )
    logo_img = _create_sample_png(tmp_path / "logo.png", color=(10, 80, 160), size=(160, 160))
    diagram_img = _create_sample_png(
        tmp_path / "diagram.png", color=(180, 50, 20), size=(170, 170)
    )

    text_bytes = _build_minimal_text_pdf(
        [
            "Sayfa 1: Mikrodenetleyici mimarisi",
            "Sayfa 2: Ayni logo tekrari ve ikon",
            "Sayfa 3: Kesme kontrolcusu diyagrami",
        ]
    )
    writer = pypdf.PdfWriter(clone_from=pypdf.PdfReader(io.BytesIO(text_bytes)))

    def _overlay(page_index: int, img_path: Path) -> None:
        buf = io.BytesIO()
        Image.open(img_path).save(buf, format="PDF")
        buf.seek(0)
        writer.pages[page_index].merge_page(pypdf.PdfReader(buf).pages[0])

    # Sayfa 1: küçük ikon + tek renk maske + tekrar eden logo
    _overlay(0, tiny_icon)
    _overlay(0, solid_mask)
    _overlay(0, logo_img)
    # Sayfa 2: aynı logo tekrar eklenir (tekilleştirilmeli)
    _overlay(1, logo_img)
    # Sayfa 3: farklı diyagram görseli
    _overlay(2, diagram_img)

    pdf_path = tmp_path / "filtreli.pdf"
    with pdf_path.open("wb") as handle:
        writer.write(handle)

    cache_dir = tmp_path / ".kasif_images"
    extracted = extract_pdf(pdf_path, image_cache_dir=cache_dir, file_key="filtre1234567890")

    assert len(extracted.images) == 2
    assert [img.position for img in extracted.images] == [1, 3]
    saved_files = list(cache_dir.rglob("*.png")) + list(cache_dir.rglob("*.jpg"))
    assert len(saved_files) == 2


def test_docx_filters_small_solid_and_deduplicates_images(tmp_path: Path) -> None:
    tiny_icon = _create_sample_png(tmp_path / "ikon.png", size=(32, 32))
    solid_box = _create_sample_png(
        tmp_path / "bos.png", color=(240, 240, 240), size=(150, 150), solid=True
    )
    logo = _create_sample_png(tmp_path / "logo.png", color=(25, 140, 90), size=(160, 160))

    docx_path = tmp_path / "tekrarli.docx"
    document = docx.Document()
    p1 = document.add_paragraph("Giriş bölümü ve küçük ikon")
    p1.add_run().add_picture(str(tiny_icon))
    p1.add_run().add_picture(str(solid_box))
    p1.add_run().add_picture(str(logo))
    p2 = document.add_paragraph("İkinci bölümde aynı logo tekrar eder")
    p2.add_run().add_picture(str(logo))
    document.save(str(docx_path))

    cache_dir = tmp_path / ".kasif_images"
    extracted = extract_docx(docx_path, image_cache_dir=cache_dir, file_key="docxdedup1234567")

    assert len(extracted.images) == 1
    assert extracted.images[0].position == 1


def test_pdf_max_pages_per_chunk_preserves_slide_granularity(tmp_path: Path) -> None:
    pages = [f"Slayt {i} kisa baslik ve ozet metni" for i in range(1, 7)]
    pdf_path = tmp_path / "slaytlar.pdf"
    pdf_path.write_bytes(_build_minimal_text_pdf(pages))

    extracted = extract_pdf(pdf_path, min_words=200, max_words=400, overlap_words=40)
    assert len(extracted.chunks) == 3
    assert [(c.start_line, c.end_line) for c in extracted.chunks] == [
        (1, 2),
        (3, 4),
        (5, 6),
    ]


def test_store_prune_orphan_images_removes_unreferenced_files(tmp_path: Path) -> None:
    db_path = tmp_path / "index.db"
    with IndexStore(db_path) as store:
        assert store.image_cache_dir is not None
        orphan_dir = store.image_cache_dir / "eski_dosya_hash"
        orphan_dir.mkdir(parents=True)
        orphan_file = orphan_dir / "sayfa_1_gorsel_1.png"
        orphan_file.write_bytes(b"stale")

        removed = store.prune_orphan_images()
        assert removed == 1
        assert not orphan_file.exists()
        assert not orphan_dir.exists()
