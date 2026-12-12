"""BilgeEmbedder cihaz/dtype, lazy loading ve hata mesajı mock testleri."""

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from kasif.embed import (
    BilgeEmbedder,
    Embedder,
    ModelLoadError,
    resolve_device_and_dtype,
)


def _fake_torch(*, cuda_available: bool) -> Any:
    return SimpleNamespace(
        cuda=SimpleNamespace(is_available=lambda: cuda_available),
        bfloat16="torch.bfloat16",
        float32="torch.float32",
    )


class _StubSentenceTransformer:
    def __init__(self, dim: int = 8) -> None:
        self._dim = dim
        self.calls: list[tuple[str, list[str], dict[str, Any]]] = []

    def get_sentence_embedding_dimension(self) -> int:
        return self._dim

    def encode_query(self, texts: list[str], **kwargs: Any) -> np.ndarray:
        self.calls.append(("query", list(texts), kwargs))
        return np.full((len(texts), self._dim), 3.0, dtype=np.float64)

    def encode_document(self, texts: list[str], **kwargs: Any) -> np.ndarray:
        self.calls.append(("document", list(texts), kwargs))
        return np.full((len(texts), self._dim), 2.0, dtype=np.float64)


def test_resolve_device_and_dtype_auto_and_manual() -> None:
    torch_cuda = _fake_torch(cuda_available=True)
    torch_cpu = _fake_torch(cuda_available=False)

    assert resolve_device_and_dtype("auto", "auto", torch_cuda) == (
        "cuda",
        "torch.bfloat16",
    )
    assert resolve_device_and_dtype("auto", "auto", torch_cpu) == (
        "cpu",
        "torch.float32",
    )
    assert resolve_device_and_dtype("cpu", "bfloat16", torch_cuda) == (
        "cpu",
        "torch.bfloat16",
    )
    assert resolve_device_and_dtype("cuda", "float32", torch_cuda) == (
        "cuda",
        "torch.float32",
    )


def test_bilge_embedder_lazy_load_and_encode_with_hf_id() -> None:
    captured: dict[str, Any] = {}
    stub = _StubSentenceTransformer(dim=8)

    def fake_loader(model_name: str, **kwargs: Any) -> _StubSentenceTransformer:
        captured["model_name"] = model_name
        captured["kwargs"] = kwargs
        return stub

    embedder = BilgeEmbedder(
        "BILGEM-AI/Bilge-embedding-1B",
        device="auto",
        dtype="auto",
        _loader=fake_loader,
        _torch_module=_fake_torch(cuda_available=True),
    )

    assert isinstance(embedder, Embedder)
    assert embedder.is_loaded is False

    # Boş liste modeli yüklemeden (0, dim) float32 döndürür.
    empty = embedder.encode_query([])
    assert empty.shape == (0, 2048)
    assert empty.dtype == np.float32
    assert embedder.is_loaded is False

    q_vecs = embedder.encode_query(["kira artış sınırı"])
    d_vecs = embedder.encode_document(["kira sözleşmesi", "ihbar süresi"])

    assert embedder.is_loaded is True
    assert embedder.dim == 8
    assert captured["model_name"] == "BILGEM-AI/Bilge-embedding-1B"
    assert captured["kwargs"] == {
        "device": "cuda",
        "trust_remote_code": True,
        "model_kwargs": {"dtype": "torch.bfloat16"},
    }
    assert q_vecs.shape == (1, 8)
    assert d_vecs.shape == (2, 8)
    assert q_vecs.dtype == np.float32
    assert d_vecs.dtype == np.float32
    assert np.allclose(np.linalg.norm(q_vecs, axis=1), 1.0, atol=1e-5)
    assert np.allclose(np.linalg.norm(d_vecs, axis=1), 1.0, atol=1e-5)
    assert stub.calls[0][0] == "query"
    assert stub.calls[1][0] == "document"
    assert stub.calls[0][2]["show_progress_bar"] is False


def test_bilge_embedder_supports_existing_local_folder(tmp_path: Path) -> None:
    model_dir = tmp_path / "Bilge-embedding-1B"
    model_dir.mkdir()
    captured: dict[str, Any] = {}

    def fake_loader(model_name: str, **kwargs: Any) -> _StubSentenceTransformer:
        captured["model_name"] = model_name
        captured["kwargs"] = kwargs
        return _StubSentenceTransformer(dim=4)

    embedder = BilgeEmbedder(
        model_dir,
        _loader=fake_loader,
        _torch_module=_fake_torch(cuda_available=False),
    )
    vecs = embedder.encode_document(["deneme"])

    assert vecs.shape == (1, 4)
    assert captured["model_name"] == str(model_dir)
    assert captured["kwargs"]["device"] == "cpu"
    assert captured["kwargs"]["model_kwargs"] == {"dtype": "torch.float32"}


def test_bilge_embedder_missing_local_folder_raises_turkish_error(tmp_path: Path) -> None:
    missing = tmp_path / "yok_model"
    embedder = BilgeEmbedder(
        missing,
        _loader=lambda *a, **kw: _StubSentenceTransformer(),
        _torch_module=_fake_torch(cuda_available=False),
    )

    with pytest.raises(ModelLoadError) as exc_info:
        embedder.load()

    msg = str(exc_info.value)
    assert "Yerel model klasörü bulunamadı" in msg
    assert "kasif.toml" in msg


@pytest.mark.parametrize(
    "raw_exc",
    [
        RuntimeError("401 Client Error: Unauthorized for url"),
        RuntimeError("403 Forbidden: Cannot access gated repo BILGEM-AI/Bilge-embedding-1B"),
        type("GatedRepoError", (Exception,), {})("Access to model is restricted"),
    ],
)
def test_bilge_embedder_gated_error_gives_turkish_login_guidance(
    raw_exc: Exception,
) -> None:
    def failing_loader(*_: Any, **__: Any) -> Any:
        raise raw_exc

    embedder = BilgeEmbedder(
        "BILGEM-AI/Bilge-embedding-1B",
        _loader=failing_loader,
        _torch_module=_fake_torch(cuda_available=False),
    )

    with pytest.raises(ModelLoadError) as exc_info:
        embedder.encode_query(["test"])

    msg = str(exc_info.value)
    assert "lisans" in msg.lower()
    assert "huggingface-cli login" in msg
    assert "kasif.toml" in msg
