"""Tree-sitter AST kod parçalama ve tur='kod' indeksleme/arama testleri."""

from __future__ import annotations

from pathlib import Path

import pytest

from kasif.chunkers.kod import chunk_code, chunk_code_text
from kasif.chunkers.pdf_docx import OptionalDependencyError
from kasif.config import ChunkConfig, IndexConfig, KasifConfig, SearchConfig
from kasif.embed import FakeEmbedder
from kasif.indexer import index_folder
from kasif.server import KasifService
from kasif.store import IndexStore


def test_python_ast_chunking_preserves_symbols_and_line_numbers(tmp_path: Path) -> None:
    py_file = tmp_path / "hesap.py"
    py_file.write_text(
        '"""Kira hesaplama modülü."""\n'
        "\n"
        "def kira_artisi_hesapla(mevcut: float, oran: float) -> float:\n"
        '    """Yeni kira bedelini hesaplar."""\n'
        "    return mevcut * (1.0 + oran)\n"
        "\n"
        "\n"
        "class SozlesmeYoneticisi:\n"
        "    def __init__(self, kiraci: str) -> None:\n"
        "        self.kiraci = kiraci\n"
        "\n"
        "    def ozet(self) -> str:\n"
        "        return self.kiraci\n",
        encoding="utf-8",
    )

    chunks = chunk_code(py_file)
    by_text = "\n---\n".join(c.text for c in chunks)
    assert "Sembol: kira_artisi_hesapla" in by_text
    assert "Sembol: SozlesmeYoneticisi" in by_text

    fn_chunk = next(c for c in chunks if "Sembol: kira_artisi_hesapla" in c.text)
    assert fn_chunk.start_line == 3
    assert fn_chunk.end_line == 5

    cls_chunk = next(c for c in chunks if "Sembol: SozlesmeYoneticisi" in c.text)
    assert cls_chunk.start_line == 8
    assert cls_chunk.end_line == 13


def test_large_class_splits_by_method_and_oversized_function_splits() -> None:
    long_body = "\n".join(f"        toplam += {i}" for i in range(1, 35))
    code = (
        "class BuyukServis:\n"
        "    def kisa_metot(self) -> int:\n"
        "        return 1\n"
        "\n"
        "    def uzun_hesap(self) -> int:\n"
        "        toplam = 0\n"
        f"{long_body}\n"
        "        return toplam\n"
    )

    chunks = chunk_code_text(
        code,
        language="python",
        display_path="servis.py",
        max_lines=15,
        max_words=200,
        overlap_lines=2,
    )

    symbols = [c.text.splitlines()[0] for c in chunks]
    assert any("Sembol: BuyukServis.kisa_metot" in s for s in symbols)
    uzun_chunks = [c for c in chunks if "Sembol: BuyukServis.uzun_hesap" in c.text]
    assert len(uzun_chunks) >= 3
    # Alt parçalarda satır aralıkları ilerler ve devam parçalarında imza korunur.
    assert uzun_chunks[0].start_line == 5
    assert uzun_chunks[-1].end_line == len(code.splitlines())
    assert "İmza: def uzun_hesap(self) -> int:" in uzun_chunks[1].text


def test_multi_language_ast_chunking_js_ts_c_cpp_cs(tmp_path: Path) -> None:
    samples = {
        "app.js": (
            "function selamVer(isim) {\n"
            "  return `Merhaba ${isim}`;\n"
            "}\n\n"
            "const kdvEkle = (tutar) => {\n"
            "  return tutar * 1.2;\n"
            "};\n",
            ("selamVer", "kdvEkle"),
        ),
        "types.ts": (
            "export interface BelgeKaydi {\n"
            "  yol: string;\n"
            "  skor: number;\n"
            "}\n\n"
            "export function formatla(k: BelgeKaydi): string {\n"
            "  return k.yol;\n"
            "}\n",
            ("BelgeKaydi", "formatla"),
        ),
        "math_util.c": (
            "int topla(int a, int b) {\n"
            "    return a + b;\n"
            "}\n",
            ("topla",),
        ),
        "vector_ops.cpp": (
            "class Vektor {\n"
            "public:\n"
            "    int boyut() const { return 2048; }\n"
            "};\n",
            ("Vektor",),
        ),
        "Servis.cs": (
            "namespace Kasif {\n"
            "    public class AramaServisi {\n"
            "        public string Ara(string sorgu) {\n"
            "            return sorgu;\n"
            "        }\n"
            "    }\n"
            "}\n",
            ("AramaServisi",),
        ),
    }

    for filename, (content, expected_symbols) in samples.items():
        path = tmp_path / filename
        path.write_text(content, encoding="utf-8")
        chunks = chunk_code(path)
        assert chunks, f"{filename} için parça üretilmedi"
        combined = "\n".join(c.text for c in chunks)
        for sym in expected_symbols:
            assert f"Sembol: {sym}" in combined, f"{filename} içinde {sym} bulunamadı"


def test_indexer_scans_code_and_docs_skips_ignored_dirs_and_filters_tur(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "proje"
    repo.mkdir()

    # Geçerli belge ve kod dosyaları
    doc_file = repo / "kilavuz.md"
    doc_file.write_text(
        "# Kira Kılavuzu\n\nKira sözleşmesi yenileme rehberi.\n",
        encoding="utf-8",
    )
    py_file = repo / "fatura.py"
    py_file.write_text(
        "def fatura_kdv_hesapla(matrah: float) -> float:\n"
        "    # Fatura KDV hesaplama fonksiyonu\n"
        "    return matrah * 0.20\n",
        encoding="utf-8",
    )
    js_file = repo / "istemci.js"
    js_file.write_text(
        "function belgeAra(sorgu) {\n"
        "  return sorgu.trim();\n"
        "}\n",
        encoding="utf-8",
    )

    # Atlanması gereken klasörler
    for ignored in (".git", ".venv", "node_modules", "__pycache__", "build", "dist"):
        d = repo / ignored
        d.mkdir()
        (d / "atlanmali.py").write_text("def atla(): pass\n", encoding="utf-8")
        (d / "atlanmali.js").write_text("function atla() {}\n", encoding="utf-8")

    config = KasifConfig(
        index=IndexConfig(folders=(repo,), db=tmp_path / "index.db"),
        chunk=ChunkConfig(min_words=50, max_words=300, overlap_words=10),
        search=SearchConfig(default_k=5, max_snippet_chars=250),
    )

    with IndexStore(config.index.db) as store:
        service = KasifService(config=config, store=store, embedder=FakeEmbedder(dim=128))
        summary = service.guncelle()

        assert "3 eklendi" in summary
        files = store.get_files()
        assert len(files) == 3
        assert files[str(doc_file.resolve())].tur == "belge"
        assert files[str(py_file.resolve())].tur == "kod"
        assert files[str(js_file.resolve())].tur == "kod"

        # tur="kod" sadece kod dosyalarını döndürür.
        kod_sonuc = service.ara("fatura kdv hesaplama fonksiyonu", tur="kod", k=5)
        assert "fatura.py" in kod_sonuc
        assert "kilavuz.md" not in kod_sonuc

        # tur="belge" sadece belgeleri döndürür.
        belge_sonuc = service.ara("kira sözleşmesi yenileme", tur="belge", k=5)
        assert "kilavuz.md" in belge_sonuc
        assert "fatura.py" not in belge_sonuc

        # getir() ile kod dosyasının ilgili satırları doğru okunur.
        kod_metni = service.getir(str(py_file), 1, 3)
        assert isinstance(kod_metni, str)
        assert "1: def fatura_kdv_hesapla" in kod_metni
        assert "3:     return matrah * 0.20" in kod_metni


def test_indexer_warns_and_skips_code_when_kod_dependency_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "proje"
    repo.mkdir()
    (repo / "not.md").write_text("# Not\n\nBelge metni.\n", encoding="utf-8")
    (repo / "kod.py").write_text("def x(): return 1\n", encoding="utf-8")

    def fake_chunk_code(*_: object, **__: object) -> object:
        raise OptionalDependencyError(
            "Kod parçalama desteği için [kod] bağımlılıklarını kurun: "
            "`pip install kasif[kod]` (tree-sitter eksik)."
        )

    monkeypatch.setattr("kasif.indexer.chunk_code", fake_chunk_code)

    with IndexStore(tmp_path / "index.db") as store:
        with pytest.warns(UserWarning, match="kod.py atlandı"):
            stats = index_folder(repo, store, FakeEmbedder(dim=64))

        assert stats.added == 1
        assert stats.skipped == 1
        assert "tree-sitter eksik" in stats.warnings[0]
        assert store.count_files() == 1
