"""belge.py parçalayıcı testleri."""

from pathlib import Path

import pytest

from kasif.chunkers.belge import chunk_document, chunk_text


def _make_paragraph(prefix: str, words: int) -> str:
    return " ".join(f"{prefix}{i}" for i in range(words))


def test_empty_and_whitespace_text_returns_no_chunks() -> None:
    assert chunk_text("") == []
    assert chunk_text("   \n\n\t  ") == []


def test_short_text_tracks_exact_line_numbers() -> None:
    text = "\n\nBirinci satır.\nİkinci satır.\n\nÜçüncü satır.\n"
    chunks = chunk_text(text)

    assert len(chunks) == 1
    assert chunks[0].start_line == 3
    assert chunks[0].end_line == 6
    assert "Birinci satır." in chunks[0].text
    assert "Üçüncü satır." in chunks[0].text


def test_heading_boundary_starts_new_chunk_after_min_words() -> None:
    lines = [
        "# Giriş",
        _make_paragraph("giris", 220),
        "",
        "## İkinci Bölüm",
        _make_paragraph("ikinci", 180),
    ]
    text = "\n".join(lines)
    chunks = chunk_text(text, min_words=200, max_words=400, overlap_words=30)

    assert len(chunks) == 2
    assert chunks[0].start_line == 1
    assert chunks[0].end_line == 2
    assert chunks[1].start_line == 4
    assert chunks[1].end_line == 5
    assert chunks[1].text.startswith("## İkinci Bölüm")


def test_paragraph_chunking_uses_overlap_and_respects_max_words() -> None:
    paragraphs = [_make_paragraph(f"p{i}_", 120) for i in range(5)]
    text = "\n\n".join(paragraphs)

    chunks = chunk_text(text, min_words=200, max_words=400, overlap_words=130)

    assert len(chunks) >= 2
    for chunk in chunks:
        assert len(chunk.text.split()) <= 400
    # Örtüşme sayesinde önceki parçanın son paragrafı sonraki parçada da yer alır.
    assert "p2_0" in chunks[0].text
    assert "p2_0" in chunks[1].text
    assert chunks[1].start_line <= chunks[0].end_line


def test_oversized_single_line_splits_within_max_words() -> None:
    long_line = _make_paragraph("uzun", 550)
    chunks = chunk_text(long_line, min_words=100, max_words=200, overlap_words=25)

    assert len(chunks) >= 3
    for chunk in chunks:
        assert chunk.start_line == 1
        assert chunk.end_line == 1
        assert len(chunk.text.split()) <= 200


def test_chunk_document_reads_utf8_file(tmp_path: Path) -> None:
    doc = tmp_path / "ornek.md"
    doc.write_text("# Başlık\n\nTürkçe karakterler: çğıöşü\n", encoding="utf-8")

    chunks = chunk_document(doc)

    assert len(chunks) == 1
    assert chunks[0].start_line == 1
    assert chunks[0].end_line == 3
    assert "çğıöşü" in chunks[0].text


def test_invalid_chunk_parameters_raise() -> None:
    with pytest.raises(ValueError):
        chunk_text("merhaba", min_words=0)
    with pytest.raises(ValueError):
        chunk_text("merhaba", min_words=300, max_words=200)
    with pytest.raises(ValueError):
        chunk_text("merhaba", min_words=100, max_words=200, overlap_words=200)
