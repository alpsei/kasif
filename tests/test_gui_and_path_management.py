"""kasif.toml yol yönetimi, tekil dosya indeksleme ve GUI arka uç testleri (ekransız)."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from kasif.config import (
    ensure_config_file,
    load_config,
    yol_cikar,
    yol_ekle,
    yollari_kaydet,
)
from kasif.embed import FakeEmbedder
from kasif.gui import format_stats_summary, run_index_sync
from kasif.server import KasifService, create_server
from kasif.store import IndexStore


def test_ensure_config_file_creates_from_defaults_and_example(tmp_path: Path) -> None:
    # Örnek dosya yokken varsayılanlarla oluşturur.
    cfg_default = tmp_path / "bos" / "kasif.toml"
    created = ensure_config_file(cfg_default)
    assert created == cfg_default
    assert cfg_default.exists()
    loaded = load_config(cfg_default)
    assert loaded.index.folders == ()
    assert loaded.model.device == "auto"

    # Yanında kasif.toml.example varsa ondan kopyalar.
    ex_dir = tmp_path / "ornekli"
    ex_dir.mkdir()
    example = ex_dir / "kasif.toml.example"
    example.write_text(
        '[model]\nname = "ozel/model"\ndevice = "cpu"\ndtype = "float32"\n\n'
        '[index]\nfolders = []\ndb = "ozel.db"\n',
        encoding="utf-8",
    )
    cfg_from_ex = ex_dir / "kasif.toml"
    ensure_config_file(cfg_from_ex)
    loaded_ex = load_config(cfg_from_ex)
    assert loaded_ex.model.name == "ozel/model"
    assert loaded_ex.model.device == "cpu"
    assert loaded_ex.index.db == (ex_dir / "ozel.db").resolve()


def test_yol_ekle_and_yol_cikar_preserve_settings_and_prevent_duplicates(
    tmp_path: Path,
) -> None:
    cfg_file = tmp_path / "kasif.toml"
    cfg_file.write_text(
        '[model]\nname = "C:/modeller/Bilge-embedding-1B"\ndevice = "cuda"\ndtype = "bfloat16"\n\n'
        '[index]\nfolders = []\ndb = "veri/indeks.db"\n\n'
        "[chunk]\nmin_words = 150\nmax_words = 350\noverlap_words = 35\n\n"
        "[search]\ndefault_k = 7\nmax_snippet_chars = 320\n",
        encoding="utf-8",
    )

    dir_a = tmp_path / "klasor_a"
    dir_a.mkdir()
    single_doc = tmp_path / "tek_belge.md"
    single_doc.write_text("# Tek Belge\n\nÖnemli içerik.\n", encoding="utf-8")

    added1, paths1 = yol_ekle(dir_a, cfg_file)
    assert added1 is True
    assert paths1 == [dir_a.resolve()]

    # Aynı yol tekrar eklenmez.
    added_dup, paths_dup = yol_ekle(dir_a, cfg_file)
    assert added_dup is False
    assert paths_dup == [dir_a.resolve()]

    # Tekil dosya da eklenebilir.
    added2, paths2 = yol_ekle(single_doc, cfg_file)
    assert added2 is True
    assert paths2 == [dir_a.resolve(), single_doc.resolve()]

    # Diğer tüm ayarlar bozulmadan korunur.
    reloaded = load_config(cfg_file)
    assert reloaded.model.name == "C:/modeller/Bilge-embedding-1B"
    assert reloaded.model.device == "cuda"
    assert reloaded.model.dtype == "bfloat16"
    assert reloaded.index.db == (tmp_path / "veri" / "indeks.db").resolve()
    assert reloaded.chunk.min_words == 150
    assert reloaded.chunk.max_words == 350
    assert reloaded.chunk.overlap_words == 35
    assert reloaded.search.default_k == 7
    assert reloaded.search.max_snippet_chars == 320

    # Çıkarma ve olmayan yolu tekrar çıkarma
    removed1, after_rem = yol_cikar(dir_a, cfg_file)
    assert removed1 is True
    assert after_rem == [single_doc.resolve()]

    removed_again, after_rem2 = yol_cikar(dir_a, cfg_file)
    assert removed_again is False
    assert after_rem2 == [single_doc.resolve()]


def test_yol_ekle_raises_for_missing_path_and_yollari_kaydet_deduplicates(
    tmp_path: Path,
) -> None:
    cfg_file = tmp_path / "kasif.toml"
    with pytest.raises(FileNotFoundError):
        yol_ekle(tmp_path / "olmayan_yol", cfg_file)

    d1 = tmp_path / "a"
    d1.mkdir()
    saved = yollari_kaydet([d1, d1], cfg_file)
    assert saved == [d1.resolve()]


def test_single_file_sync_getir_security_and_cleanup(tmp_path: Path) -> None:
    cfg_file = tmp_path / "kasif.toml"
    db_file = tmp_path / "index.db"
    cfg_file.write_text(
        f'[index]\nfolders = []\ndb = "{db_file.as_posix()}"\n',
        encoding="utf-8",
    )

    izinli_dosya = tmp_path / "izinli_not.md"
    izinli_dosya.write_text(
        "# Kira Sözleşmesi\n\nTekil dosya olarak eklenen kira notu.\n",
        encoding="utf-8",
    )
    izinsiz_kardes = tmp_path / "gizli_kardes.md"
    izinsiz_kardes.write_text("Bu dosyaya erişilmemeli.\n", encoding="utf-8")

    izinli_kod = tmp_path / "yardimci.py"
    izinli_kod.write_text(
        "def selamla(ad: str) -> str:\n    return f'Merhaba {ad}'\n",
        encoding="utf-8",
    )

    yol_ekle(izinli_dosya, cfg_file)
    yol_ekle(izinli_kod, cfg_file)

    embedder = FakeEmbedder(dim=128)
    stats1, _ = run_index_sync(cfg_file, embedder=embedder)
    assert stats1.added == 2
    assert stats1.deleted == 0
    summary = format_stats_summary(stats1)
    assert "2 eklendi" in summary

    config = load_config(cfg_file)
    with IndexStore(config.index.db) as store:
        service = KasifService(config=config, store=store, embedder=embedder)

        # Tekil belge ve kod dosyaları aranabilir.
        assert "izinli_not.md" in service.ara("kira notu", tur="belge", k=3)
        assert "yardimci.py" in service.ara("selamla", tur="kod", k=3)

        # getir() izinli tekil dosyayı okur, aynı dizindeki izinsiz kardeşi reddeder.
        text = service.getir(str(izinli_dosya), 1, 3)
        assert isinstance(text, str)
        assert "Tekil dosya" in text
        with pytest.raises(PermissionError):
            service.getir(str(izinsiz_kardes), 1, 1)

        # MCP sunucusu kasif.toml değiştirme aracı sunmaz (salt okunur; gui_ac parametresizdir).
        server = create_server(service)
        tool_names = {t.name for t in asyncio.run(server.list_tools())}
        assert tool_names == {"ara", "getir", "guncelle", "gui_ac", "search_images"}

    # Dosyalar listeden çıkarılıp tekrar senkronize edilince veritabanı temizlenir.
    yol_cikar(izinli_dosya, cfg_file)
    yol_cikar(izinli_kod, cfg_file)
    stats2, _ = run_index_sync(cfg_file, embedder=embedder)
    assert stats2.deleted == 2

    with IndexStore(db_file) as store:
        assert store.count_files() == 0
        assert store.count_chunks() == 0
