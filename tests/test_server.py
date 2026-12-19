"""MCP sunucusu (ara, getir, guncelle) birim testleri."""

import asyncio
from pathlib import Path
import subprocess
import sys
from typing import Any

import pytest

from kasif.config import ChunkConfig, IndexConfig, KasifConfig, SearchConfig
from kasif.embed import FakeEmbedder
from kasif.server import KasifService, create_server
from kasif.store import IndexStore


def _make_service(tmp_path: Path) -> tuple[KasifService, Path, IndexStore]:
    docs_dir = tmp_path / "izinli"
    docs_dir.mkdir()

    config = KasifConfig(
        index=IndexConfig(folders=(docs_dir,), db=tmp_path / "index.db"),
        chunk=ChunkConfig(min_words=50, max_words=100, overlap_words=10),
        search=SearchConfig(default_k=3, max_snippet_chars=120),
    )
    store = IndexStore(config.index.db)
    service = KasifService(config=config, store=store, embedder=FakeEmbedder(dim=128))
    return service, docs_dir, store


def test_guncelle_and_ara_end_to_end(tmp_path: Path) -> None:
    service, docs_dir, store = _make_service(tmp_path)
    try:
        kira_file = docs_dir / "kira.md"
        kira_file.write_text(
            "# Kira Artış Sınırı\n\n"
            "Konut kira artış sınırı sözleşme yenileme döneminde belirlenir. "
            + ("Ek açıklama metni. " * 20),
            encoding="utf-8",
        )
        not_file = docs_dir / "notlar.txt"
        not_file.write_text("Alışveriş listesi: elma, armut, ekmek.\n", encoding="utf-8")

        summary1 = service.guncelle()
        assert "2 eklendi" in summary1
        assert "0 silindi" in summary1

        result = service.ara("kira artış sınırı", k=2)
        assert str(kira_file.resolve()) in result
        assert "..." in result  # max_snippet_chars=120 kısaltması uygulanır

        # Dosya silinince guncelle temizler.
        not_file.unlink()
        summary2 = service.guncelle()
        assert "1 silindi" in summary2
        assert "1 değişmedi" in summary2

        # Kod türünde kayıt yokken tur='kod' boş sonuç döner.
        assert service.ara("kira", tur="kod") == "Eşleşen sonuç bulunamadı."
    finally:
        store.close()


def test_getir_reads_allowed_file_and_blocks_outside_paths(tmp_path: Path) -> None:
    service, docs_dir, store = _make_service(tmp_path)
    try:
        allowed_file = docs_dir / "sozlesme.txt"
        allowed_file.write_text(
            "Satır 1\nSatır 2\nSatır 3\nSatır 4\n",
            encoding="utf-8",
        )
        outside_file = tmp_path / "gizli.txt"
        outside_file.write_text("Gizli içerik\n", encoding="utf-8")

        # Mutlak yol ile izinli dosya okunabilir.
        out_abs = service.getir(str(allowed_file), 2, 3)
        assert "2: Satır 2" in out_abs
        assert "3: Satır 3" in out_abs
        assert "Satır 1" not in out_abs

        # Göreli yol ile izinli dosya okunabilir.
        out_rel = service.getir("sozlesme.txt", 1, 2)
        assert "1: Satır 1" in out_rel

        # İzinli klasör dışındaki mutlak yol engellenir.
        with pytest.raises(PermissionError):
            service.getir(str(outside_file), 1, 1)

        # Path traversal (../) engellenir.
        with pytest.raises(PermissionError):
            service.getir("../gizli.txt", 1, 1)

        # Geçersiz satır aralığı hata verir.
        with pytest.raises(ValueError):
            service.getir("sozlesme.txt", 0, 2)
        with pytest.raises(ValueError):
            service.getir("sozlesme.txt", 3, 2)
    finally:
        store.close()


def test_create_server_registers_mcp_tools_and_kasif_gui_prompt(tmp_path: Path) -> None:
    service, _, store = _make_service(tmp_path)
    try:
        server = create_server(service)
        tools = asyncio.run(server.list_tools())
        tool_names = {tool.name for tool in tools}
        assert tool_names == {"ara", "getir", "guncelle", "gui_ac", "search_images"}

        gui_tool = next(t for t in tools if t.name == "gui_ac")
        assert gui_tool.input_schema.get("properties", {}) == {}

        prompts = asyncio.run(server.list_prompts())
        prompt_names = {p.name for p in prompts}
        assert "kasif-gui" in prompt_names

        prompt_result = asyncio.run(server.get_prompt("kasif-gui"))
        assert prompt_result.messages
        assert "gui_ac" in prompt_result.messages[0].content.text
    finally:
        store.close()


def test_gui_ac_launches_background_process_with_active_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg_path = tmp_path / "ozel_kasif.toml"
    docs_dir = tmp_path / "belgeler"
    docs_dir.mkdir()
    config = KasifConfig(index=IndexConfig(folders=(docs_dir,), db=tmp_path / "index.db"))

    captured: dict[str, Any] = {}

    class _FakePopen:
        def __init__(self, cmd: list[str], **kwargs: Any) -> None:
            captured["cmd"] = cmd
            captured["kwargs"] = kwargs

    monkeypatch.setattr("kasif.server.subprocess.Popen", _FakePopen)

    with IndexStore(config.index.db) as store:
        service = KasifService(
            config=config,
            store=store,
            embedder=FakeEmbedder(dim=64),
            config_path=cfg_path,
        )
        server = create_server(service)
        result = asyncio.run(server.call_tool("gui_ac", {}))

    assert result.is_error is False
    assert "masaüstü arayüzü açıldı" in result.content[0].text
    assert captured["cmd"] == [
        sys.executable,
        "-m",
        "kasif.gui",
        "--config",
        str(cfg_path.resolve()),
    ]
    assert captured["kwargs"]["stdin"] == subprocess.DEVNULL
    assert captured["kwargs"]["stdout"] == subprocess.DEVNULL
    assert captured["kwargs"]["stderr"] == subprocess.DEVNULL
    assert captured["kwargs"]["close_fds"] is True
    if sys.platform == "win32":
        assert captured["kwargs"]["creationflags"] == subprocess.CREATE_NO_WINDOW


def test_server_lazy_loads_embedder_only_on_ara_or_guncelle(tmp_path: Path) -> None:
    docs_dir = tmp_path / "belgeler"
    docs_dir.mkdir()
    doc = docs_dir / "ornek.txt"
    doc.write_text("Satır bir\nKira sözleşmesi metni\n", encoding="utf-8")

    config = KasifConfig(
        index=IndexConfig(folders=(docs_dir,), db=tmp_path / "lazy.db"),
    )
    factory_calls = 0

    def factory() -> FakeEmbedder:
        nonlocal factory_calls
        factory_calls += 1
        return FakeEmbedder(dim=64)

    with IndexStore(config.index.db) as store:
        service = KasifService(config=config, store=store, embedder_factory=factory)
        assert factory_calls == 0

        # getir() modeli yüklemez.
        text = service.getir("ornek.txt", 1, 2)
        assert "Satır bir" in text
        assert factory_calls == 0

        # İlk guncelle() çağrısı embedder'ı bir kez oluşturur.
        service.guncelle()
        assert factory_calls == 1

        # Sonraki ara() çağrısı aynı embedder'ı yeniden kullanır.
        result = service.ara("kira sözleşmesi", k=1)
        assert "ornek.txt" in result
        assert factory_calls == 1
