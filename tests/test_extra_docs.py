"""Excel (.xlsx), CSV (.csv), HTML (.html/.htm) ve PowerPoint (.pptx) okuyucu testleri."""

from __future__ import annotations

from pathlib import Path

import openpyxl
from pptx import Presentation
import pytest

from kasif.chunkers.extra_docs import (
    extract_csv,
    extract_html,
    extract_pptx,
    extract_xlsx,
    read_csv_rows,
    read_html_blocks,
    read_pptx_slides,
    read_xlsx_rows,
)
from kasif.config import ChunkConfig, IndexConfig, KasifConfig, SearchConfig
from kasif.embed import FakeEmbedder
from kasif.indexer import index_folder, sync_targets
from kasif.server import KasifService
from kasif.store import IndexStore


def _create_sample_xlsx(path: Path) -> Path:
    wb = openpyxl.Workbook()
    ws1 = wb.active
    ws1.title = "Burslar"
    ws1.append(["Program", "Aylık Tutar", "Koşul"])
    ws1.append(["Lisans Bursu", 3000, "Başarılı ve ihtiyaç sahibi öğrenci"])
    ws1.append(["Yüksek Lisans", 6000, "Tezli program kaydı"])

    ws2 = wb.create_sheet("Yurtlar")
    ws2.append(["Tip", "Ücret"])
    ws2.append(["Tip 6", 1200])

    wb.save(str(path))
    wb.close()
    return path


def _create_sample_pptx(path: Path) -> Path:
    prs = Presentation()
    layout_title_content = prs.slide_layouts[1]

    s1 = prs.slides.add_slide(layout_title_content)
    s1.shapes.title.text = "Yatay Geçiş Süreci"
    s1.placeholders[1].text = "Başvurular Ağustos ayında çevrimiçi alınır.\nNot ortalaması en az 3.00 olmalıdır."
    s1.notes_slide.notes_text_frame.text = "Ek kontenjan bilgisi senato kararına bağlıdır."

    s2 = prs.slides.add_slide(prs.slide_layouts[5])
    s2.shapes.title.text = "Kontenjan Tablosu"
    table_shape = s2.shapes.add_table(2, 2, 100000, 1500000, 4000000, 1000000)
    table = table_shape.table
    table.cell(0, 0).text = "Bölüm"
    table.cell(0, 1).text = "Kontenjan"
    table.cell(1, 0).text = "Bilgisayar Mühendisliği"
    table.cell(1, 1).text = "5"

    prs.save(str(path))
    return path


def test_csv_extraction_semicolon_and_read_rows(tmp_path: Path) -> None:
    csv_file = tmp_path / "takvim.csv"
    csv_file.write_text(
        "\ufeffEtkinlik;Tarih;Açıklama\n"
        "Yurt Başvurusu;15 Ağustos;E-Devlet üzerinden yapılır\n"
        "Burs Sonucu;10 Kasım;Sonuç ekranından duyurulur\n",
        encoding="utf-8",
    )

    chunks = extract_csv(csv_file, min_words=20, max_words=100, overlap_words=5)
    assert chunks
    combined = "\n".join(c.text for c in chunks)
    assert "Etkinlik: Yurt Başvurusu" in combined
    assert "Tarih: 15 Ağustos" in combined

    ranged = read_csv_rows(csv_file, 2, 3)
    assert "Yurt Başvurusu" in ranged
    assert "Burs Sonucu" in ranged


def test_xlsx_extraction_and_read_rows(tmp_path: Path) -> None:
    xlsx_file = _create_sample_xlsx(tmp_path / "burs_tablosu.xlsx")

    chunks = extract_xlsx(xlsx_file, min_words=20, max_words=120, overlap_words=10)
    assert chunks
    combined = "\n".join(c.text for c in chunks)
    assert "Sayfa: Burslar" in combined
    assert "Lisans Bursu" in combined
    assert "Sayfa: Yurtlar" in combined
    assert "Tip 6" in combined

    ranged = read_xlsx_rows(xlsx_file, 1, 3)
    assert "Burslar" in ranged
    assert "Yüksek Lisans" in ranged


def test_html_extraction_strips_scripts_and_styles(tmp_path: Path) -> None:
    html_file = tmp_path / "duyuru.html"
    html_file.write_text(
        """<!DOCTYPE html>
        <html lang="tr">
        <head>
            <title>KYK Burs Duyurusu</title>
            <style>body { color: red; } .hidden-css-token { display: none; }</style>
            <script>const SECRET_SCRIPT_VAR = "gizli_js";</script>
        </head>
        <body>
            <h1>Başvuru Koşulları</h1>
            <p>Öğrenciler e-Devlet şifresiyle başvuru formunu doldurmalıdır.</p>
            <table>
                <tr><th>Kategori</th><th>Belge</th></tr>
                <tr><td>Öncelikli</td><td>Şehit yakını belgesi</td></tr>
            </table>
            <script>console.log("atilan_kod");</script>
        </body>
        </html>""",
        encoding="utf-8",
    )

    chunks = extract_html(html_file, min_words=20, max_words=120, overlap_words=10)
    assert chunks
    combined = "\n".join(c.text for c in chunks)
    assert "KYK Burs Duyurusu" in combined
    assert "Başvuru Koşulları" in combined
    assert "e-Devlet şifresiyle" in combined
    assert "Şehit yakını belgesi" in combined
    assert "SECRET_SCRIPT_VAR" not in combined
    assert "hidden-css-token" not in combined
    assert "atilan_kod" not in combined

    ranged = read_html_blocks(html_file, 1, 4)
    assert "KYK Burs Duyurusu" in ranged


def test_pptx_extraction_includes_slides_tables_and_notes(tmp_path: Path) -> None:
    pptx_file = _create_sample_pptx(tmp_path / "sunum.pptx")

    chunks = extract_pptx(pptx_file, min_words=20, max_words=120, overlap_words=10)
    assert chunks
    combined = "\n".join(c.text for c in chunks)
    assert "Slayt 1: Yatay Geçiş Süreci" in combined
    assert "Not ortalaması en az 3.00" in combined
    assert "Konuşmacı Notları: Ek kontenjan bilgisi" in combined
    assert "Bilgisayar Mühendisliği" in combined

    slide_text = read_pptx_slides(pptx_file, 1, 2)
    assert "--- Slayt 1 ---" in slide_text
    assert "--- Slayt 2 ---" in slide_text
    assert "Bilgisayar Mühendisliği" in slide_text


def test_end_to_end_indexing_search_getir_and_progress_for_new_formats(
    tmp_path: Path,
) -> None:
    docs_dir = tmp_path / "karisik_belgeler"
    docs_dir.mkdir()

    (docs_dir / "liste.csv").write_text(
        "Ad,Rol\nAyşe,Araştırmacı\nMehmet,Avukat\n", encoding="utf-8"
    )
    _create_sample_xlsx(docs_dir / "tablo.xlsx")
    (docs_dir / "sayfa.htm").write_text(
        "<html><body><h2>Disiplin Kuralları</h2><p>Yurt sessizlik saatleri 23:00 sonrası başlar.</p></body></html>",
        encoding="utf-8",
    )
    _create_sample_pptx(docs_dir / "yatay.pptx")

    db_path = tmp_path / "index.db"
    embedder = FakeEmbedder(dim=128)
    progress_events: list[tuple[int, int, str]] = []

    with IndexStore(db_path) as store:
        stats = sync_targets(
            [docs_dir],
            store,
            embedder,
            min_words=20,
            max_words=120,
            overlap_words=10,
            progress_callback=lambda cur, tot, name: progress_events.append(
                (cur, tot, name)
            ),
        )
        assert stats.added == 4
        assert stats.skipped == 0
        assert len(progress_events) == 4
        assert progress_events[-1][0] == 4
        assert progress_events[-1][1] == 4

        config = KasifConfig(
            index=IndexConfig(folders=(docs_dir,), db=db_path),
            chunk=ChunkConfig(min_words=20, max_words=120, overlap_words=10),
            search=SearchConfig(default_k=5, max_snippet_chars=300),
        )
        service = KasifService(config=config, store=store, embedder=embedder)

        assert "sayfa.htm" in service.ara("sessizlik saatleri", k=4)
        assert "tablo.xlsx" in service.ara("Lisans Bursu", k=4)
        assert "yatay.pptx" in service.ara("Kontenjan Bilgisayar Mühendisliği", k=4)
        assert "liste.csv" in service.ara("Araştırmacı Avukat", k=4)

        assert "Yurt sessizlik saatleri" in str(service.getir("sayfa.htm", 1, 3))
        assert "Lisans Bursu" in str(service.getir("tablo.xlsx", 1, 3))
        assert "Yatay Geçiş Süreci" in str(service.getir("yatay.pptx", 1, 1))
        assert "Ayşe" in str(service.getir("liste.csv", 1, 3))
