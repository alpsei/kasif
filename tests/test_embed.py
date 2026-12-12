"""Embedder arayüzü ve FakeEmbedder testleri."""

import numpy as np
import pytest

from kasif.embed import Embedder, FakeEmbedder


def test_fake_embedder_implements_protocol() -> None:
    embedder = FakeEmbedder()
    assert isinstance(embedder, Embedder)
    assert embedder.dim == 2048


def test_fake_embedder_invalid_dim_raises() -> None:
    with pytest.raises(ValueError):
        FakeEmbedder(dim=0)
    with pytest.raises(ValueError):
        FakeEmbedder(dim=-16)


def test_encode_shape_and_dtype() -> None:
    embedder = FakeEmbedder(dim=64)
    texts = ["Kira artış sınırı nedir?", "Sözleşme fesih koşulları"]

    query_vecs = embedder.encode_query(texts)
    doc_vecs = embedder.encode_document(texts)

    assert query_vecs.shape == (2, 64)
    assert doc_vecs.shape == (2, 64)
    assert query_vecs.dtype == np.float32
    assert doc_vecs.dtype == np.float32


def test_encode_empty_list() -> None:
    embedder = FakeEmbedder(dim=32)

    query_vecs = embedder.encode_query([])
    doc_vecs = embedder.encode_document([])

    assert query_vecs.shape == (0, 32)
    assert doc_vecs.shape == (0, 32)
    assert query_vecs.dtype == np.float32
    assert doc_vecs.dtype == np.float32


def test_outputs_are_l2_normalized() -> None:
    embedder = FakeEmbedder(dim=128)
    texts = ["Türkçe belge araması", "", "   ", "12345"]

    vecs = embedder.encode_document(texts)
    norms = np.linalg.norm(vecs, axis=1)

    assert np.allclose(norms, 1.0, atol=1e-5)


def test_outputs_are_deterministic() -> None:
    embedder_a = FakeEmbedder(dim=64)
    embedder_b = FakeEmbedder(dim=64)
    texts = ["Kira sözleşmesi", "İhbar süresi"]

    vecs_a = embedder_a.encode_query(texts)
    vecs_b = embedder_b.encode_query(texts)

    assert np.array_equal(vecs_a, vecs_b)


def test_similar_turkish_texts_score_higher() -> None:
    embedder = FakeEmbedder(dim=256)
    query = embedder.encode_query(["kira artış sınırı"])[0]
    docs = embedder.encode_document(
        [
            "Konut kira artış sınırı hakkında yasal düzenleme",
            "Hava durumu yarın parçalı bulutlu olacak",
        ]
    )

    scores = docs @ query
    assert scores[0] > scores[1]
