"""Embedder arayüzü, BİLGE uygulaması ve test amaçlı sahte embedder."""

from __future__ import annotations

from collections import Counter
import hashlib
from pathlib import Path
import re
from typing import Any, Callable, Mapping, Protocol, runtime_checkable

import numpy as np

from kasif.config import DEFAULT_MODEL_NAME, VALID_DEVICES, VALID_DTYPES

_TOKEN_RE = re.compile(r"\w+", re.UNICODE)
_WINDOWS_DRIVE_RE = re.compile(r"^[A-Za-z]:[\\/]")
_GATED_KEYWORDS = (
    "gated",
    "401",
    "403",
    "unauthorized",
    "forbidden",
    "must be authenticated",
    "access to model",
    "cannot access gated repo",
)


class ModelLoadError(RuntimeError):
    """Embedding modeli yüklenirken oluşan kullanıcı dostu hata."""


@runtime_checkable
class Embedder(Protocol):
    """Metinleri L2-normalize float32 vektörlere dönüştüren arayüz."""

    dim: int

    def encode_query(self, texts: list[str]) -> np.ndarray:
        """Arama sorgularını vektörleştirir."""
        ...

    def encode_document(self, texts: list[str]) -> np.ndarray:
        """İndekslenecek belge/kod parçalarını vektörleştirir."""
        ...


def _normalize_float32(array: Any, dim: int) -> np.ndarray:
    matrix = np.asarray(array, dtype=np.float32)
    if matrix.size == 0:
        return np.empty((0, dim), dtype=np.float32)
    if matrix.ndim == 1:
        matrix = matrix.reshape(1, -1)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms = np.where(norms == 0.0, 1.0, norms)
    return (matrix / norms).astype(np.float32, copy=False)


def resolve_device_and_dtype(
    device: str,
    dtype: str,
    torch_module: Any,
) -> tuple[str, Any]:
    """Cihaz ve veri tipini otomatik veya kullanıcı ayarına göre belirler."""
    if device not in VALID_DEVICES:
        raise ValueError(
            f"Geçersiz cihaz ayarı: {device!r}. Beklenen: auto, cpu, cuda veya mps."
        )
    if dtype not in VALID_DTYPES:
        raise ValueError(
            f"Geçersiz dtype ayarı: {dtype!r}. Beklenen: auto, float32 veya bfloat16."
        )

    if device == "auto":
        resolved_device = "cuda" if torch_module.cuda.is_available() else "cpu"
    else:
        resolved_device = device

    if dtype == "auto":
        resolved_dtype = (
            torch_module.bfloat16 if resolved_device == "cuda" else torch_module.float32
        )
    elif dtype == "bfloat16":
        resolved_dtype = torch_module.bfloat16
    else:
        resolved_dtype = torch_module.float32

    return resolved_device, resolved_dtype


def _looks_like_local_path(value: str) -> bool:
    return (
        value.startswith((".", "~", "/", "\\"))
        or bool(_WINDOWS_DRIVE_RE.match(value))
        or "\\" in value
    )


def _is_gated_or_auth_error(exc: Exception) -> bool:
    cls_name = type(exc).__name__.lower()
    if "gated" in cls_name:
        return True

    response = getattr(exc, "response", None)
    status_code = getattr(response, "status_code", None)
    if status_code in (401, 403):
        return True

    msg = str(exc).lower()
    return any(keyword in msg for keyword in _GATED_KEYWORDS)


def _format_load_error(model_name_or_path: str, exc: Exception) -> ModelLoadError:
    if _is_gated_or_auth_error(exc):
        return ModelLoadError(
            f"'{model_name_or_path}' modeline erişim izni alınamadı (lisans/yetkilendirme eksik). "
            "Hugging Face üzerinde model sayfasındaki lisans koşullarını onaylayın "
            "(https://huggingface.co/BILGEM-AI/Bilge-embedding-1B) ve terminalde "
            "`huggingface-cli login` komutuyla giriş yapın. "
            "Modeli yerelde indirdiyseniz `kasif.toml` dosyasındaki `[model] name` alanına "
            "yerel klasör yolunu yazabilirsiniz."
        )
    return ModelLoadError(f"Model yüklenemedi ({model_name_or_path}): {exc}")


class BilgeEmbedder:
    """BILGEM-AI/Bilge-embedding-1B için tembel yüklemeli SentenceTransformer embedder."""

    def __init__(
        self,
        model_name_or_path: str | Path = DEFAULT_MODEL_NAME,
        *,
        device: str = "auto",
        dtype: str = "auto",
        dim: int = 2048,
        model_paths: Mapping[str, str] | None = None,
        _loader: Callable[..., Any] | None = None,
        _torch_module: Any | None = None,
    ) -> None:
        if device not in VALID_DEVICES:
            raise ValueError(
                f"Geçersiz cihaz ayarı: {device!r}. Beklenen: auto, cpu, cuda veya mps."
            )
        if dtype not in VALID_DTYPES:
            raise ValueError(
                f"Geçersiz dtype ayarı: {dtype!r}. Beklenen: auto, float32 veya bfloat16."
            )
        if dim <= 0:
            raise ValueError("Vektör boyutu (dim) pozitif bir tam sayı olmalıdır.")

        if isinstance(model_name_or_path, Path):
            resolved_source = str(model_name_or_path.expanduser())
        elif model_name_or_path.startswith("~"):
            resolved_source = str(Path(model_name_or_path).expanduser())
        else:
            resolved_source = model_name_or_path

        if model_paths:
            custom_bilge = str(model_paths.get("bilge", "")).strip()
            if custom_bilge:
                candidate = Path(custom_bilge).expanduser().resolve()
                if candidate.exists() and candidate.is_dir():
                    resolved_source = str(candidate)

        self.model_name_or_path = resolved_source

        self.device = device
        self.dtype = dtype
        self.dim = dim
        self._loader = _loader
        self._torch_module = _torch_module
        self._model: Any | None = None
        self.resolved_device: str | None = None
        self.resolved_dtype: Any | None = None

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def load(self) -> Any:
        """Modeli henüz yüklenmediyse yükler ve döndürür."""
        if self._model is not None:
            return self._model

        if _looks_like_local_path(self.model_name_or_path):
            local_path = Path(self.model_name_or_path)
            if not local_path.exists():
                raise ModelLoadError(
                    f"Yerel model klasörü bulunamadı: {local_path}. "
                    "`kasif.toml` içindeki `[model] name` yolunu kontrol edin veya "
                    "Hugging Face model kimliğini (`BILGEM-AI/Bilge-embedding-1B`) kullanın."
                )

        torch_mod = self._torch_module
        loader = self._loader
        if torch_mod is None or loader is None:
            try:
                if torch_mod is None:
                    import torch as torch_mod
                if loader is None:
                    from sentence_transformers import SentenceTransformer as loader
            except ImportError as exc:
                raise ModelLoadError(
                    "BİLGE modelini çalıştırmak için `torch`, `transformers` ve "
                    "`sentence-transformers` paketleri gereklidir."
                ) from exc

        resolved_device, resolved_dtype = resolve_device_and_dtype(
            self.device, self.dtype, torch_mod
        )

        try:
            model = loader(
                self.model_name_or_path,
                device=resolved_device,
                trust_remote_code=True,
                model_kwargs={"dtype": resolved_dtype},
            )
        except Exception as exc:
            raise _format_load_error(self.model_name_or_path, exc) from exc

        get_dim = getattr(model, "get_embedding_dimension", None) or getattr(
            model, "get_sentence_embedding_dimension", None
        )
        if callable(get_dim):
            detected_dim = get_dim()
            if isinstance(detected_dim, int) and detected_dim > 0:
                self.dim = detected_dim

        self.resolved_device = resolved_device
        self.resolved_dtype = resolved_dtype
        self._model = model
        return model

    def encode_query(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, self.dim), dtype=np.float32)
        model = self.load()
        raw = model.encode_query(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return _normalize_float32(raw, self.dim)

    def encode_document(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, self.dim), dtype=np.float32)
        model = self.load()
        raw = model.encode_document(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return _normalize_float32(raw, self.dim)


class FakeEmbedder:
    """Testler için deterministik, hızlı ve L2-normalize sahte embedder."""

    def __init__(self, dim: int = 2048) -> None:
        if dim <= 0:
            raise ValueError("Vektör boyutu (dim) pozitif bir tam sayı olmalıdır.")
        self.dim = dim

    def encode_query(self, texts: list[str]) -> np.ndarray:
        return self._encode(texts)

    def encode_document(self, texts: list[str]) -> np.ndarray:
        return self._encode(texts)

    def _encode(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, self.dim), dtype=np.float32)

        vectors = np.stack([self._encode_single(text) for text in texts], axis=0)
        return vectors.astype(np.float32, copy=False)

    def _encode_single(self, text: str) -> np.ndarray:
        tokens = _TOKEN_RE.findall(text.lower())
        if not tokens:
            vec = self._vector_for_key(text)
        else:
            vec = np.zeros(self.dim, dtype=np.float64)
            for token, count in Counter(tokens).items():
                vec += count * self._vector_for_key(token)

        norm = float(np.linalg.norm(vec))
        if norm == 0.0:
            vec = self._vector_for_key(f"fallback:{text}")
            norm = float(np.linalg.norm(vec))

        return (vec / norm).astype(np.float32)

    def _vector_for_key(self, key: str) -> np.ndarray:
        digest = hashlib.sha256(key.encode("utf-8")).digest()
        seed = int.from_bytes(digest[:8], "little")
        rng = np.random.default_rng(seed)
        return rng.standard_normal(self.dim)
