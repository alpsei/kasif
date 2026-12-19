"""Gözcü-Bilge v2 (DualResidualMLP) görsel embedding ve 6 GB VRAM uyumlu tembel yükleyici."""

from __future__ import annotations

from collections import Counter
import gc
import hashlib
import json
import math
from pathlib import Path
import re
from typing import Any, Callable, Mapping, Protocol, Sequence, runtime_checkable

import numpy as np

from kasif.config import (
    DEFAULT_VISION_ADAPTER,
    DEFAULT_VISION_BACKBONE,
    VALID_DEVICES,
    VALID_DTYPES,
)
from kasif.embed import (
    Embedder,
    ModelLoadError,
    _looks_like_local_path,
    _normalize_float32,
    resolve_device_and_dtype,
)

VISION_EMBEDDING_DIM = 768
DEFAULT_IMG_DIM = 1152
DEFAULT_TXT_DIM = 2048
DEFAULT_NUM_BLOCKS = 1
DEFAULT_DROPOUT = 0.4

_TOKEN_RE = re.compile(r"\w+", re.UNICODE)
_LAZY_TORCH_CLASSES: dict[str, Any] = {}


@runtime_checkable
class VisionEmbedder(Protocol):
    """Görselleri ve Türkçe sorguları ortak 768-boyutlu uzaya projekte eden arayüz."""

    dim: int

    def encode_images(self, image_paths: Sequence[str | Path]) -> np.ndarray:
        """Görsel dosyalarını 768-boyutlu L2-normalize float32 vektörlere dönüştürür."""
        ...

    def encode_text_query(
        self, texts: list[str], text_embedder: Embedder
    ) -> np.ndarray:
        """Türkçe metin sorgularını mevcut metin embedder + metin projeksiyonu ile vektörleştirir."""
        ...


def _build_torch_adapter_classes(torch_mod: Any | None = None) -> tuple[type, type]:
    """alpsei/gozcu-bilge-v2 ile birebir uyumlu ResidualBlock ve DualResidualMLP sınıfları."""
    if torch_mod is None:
        if "DualResidualMLP" in _LAZY_TORCH_CLASSES:
            return (
                _LAZY_TORCH_CLASSES["ResidualBlock"],
                _LAZY_TORCH_CLASSES["DualResidualMLP"],
            )
        try:
            import torch as torch_mod
        except ImportError as exc:
            raise ModelLoadError(
                "Gözcü-Bilge v2 görsel arama modeli için `torch` paketi gereklidir."
            ) from exc

    nn = torch_mod.nn
    F = torch_mod.nn.functional

    class ResidualBlock(nn.Module):
        def __init__(self, dim: int, dropout: float = DEFAULT_DROPOUT) -> None:
            super().__init__()
            self.block = nn.Sequential(
                nn.LayerNorm(dim),
                nn.Linear(dim, dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(dim, dim),
                nn.Dropout(dropout),
            )

        def forward(self, x: Any) -> Any:
            return x + self.block(x)

    class DualResidualMLP(nn.Module):
        def __init__(
            self,
            img_dim: int = DEFAULT_IMG_DIM,
            txt_dim: int = DEFAULT_TXT_DIM,
            proj_dim: int = VISION_EMBEDDING_DIM,
            num_blocks: int = DEFAULT_NUM_BLOCKS,
            dropout: float = DEFAULT_DROPOUT,
        ) -> None:
            super().__init__()
            self.img_in = nn.Sequential(
                nn.LayerNorm(img_dim),
                nn.Linear(img_dim, proj_dim),
                nn.GELU(),
                nn.Dropout(dropout),
            )
            self.txt_in = nn.Sequential(
                nn.LayerNorm(txt_dim),
                nn.Linear(txt_dim, proj_dim),
                nn.GELU(),
                nn.Dropout(dropout),
            )
            self.img_blocks = nn.Sequential(
                *[ResidualBlock(proj_dim, dropout) for _ in range(num_blocks)]
            )
            self.txt_blocks = nn.Sequential(
                *[ResidualBlock(proj_dim, dropout) for _ in range(num_blocks)]
            )
            self.img_out = nn.Sequential(
                nn.LayerNorm(proj_dim),
                nn.Linear(proj_dim, proj_dim),
            )
            self.txt_out = nn.Sequential(
                nn.LayerNorm(proj_dim),
                nn.Linear(proj_dim, proj_dim),
            )
            self.logit_scale = nn.Parameter(
                torch_mod.ones([]) * math.log(1 / 0.07)
            )

        def encode_image(self, x: Any) -> Any:
            return F.normalize(
                self.img_out(self.img_blocks(self.img_in(x))), p=2, dim=-1
            )

        def encode_text(self, x: Any) -> Any:
            return F.normalize(
                self.txt_out(self.txt_blocks(self.txt_in(x))), p=2, dim=-1
            )

        def forward(self, img_emb: Any, txt_emb: Any) -> tuple[Any, Any, Any]:
            i = self.encode_image(img_emb)
            t = self.encode_text(txt_emb)
            scale = self.logit_scale.exp().clamp(max=100.0)
            return i, t, scale

    if not _LAZY_TORCH_CLASSES:
        _LAZY_TORCH_CLASSES["ResidualBlock"] = ResidualBlock
        _LAZY_TORCH_CLASSES["DualResidualMLP"] = DualResidualMLP

    return ResidualBlock, DualResidualMLP


def create_dual_residual_mlp(
    *,
    img_dim: int = DEFAULT_IMG_DIM,
    txt_dim: int = DEFAULT_TXT_DIM,
    proj_dim: int = VISION_EMBEDDING_DIM,
    num_blocks: int = DEFAULT_NUM_BLOCKS,
    dropout: float = DEFAULT_DROPOUT,
    torch_module: Any | None = None,
) -> Any:
    """DualResidualMLP adaptör örneğini oluşturur."""
    _, cls = _build_torch_adapter_classes(torch_module)
    return cls(
        img_dim=img_dim,
        txt_dim=txt_dim,
        proj_dim=proj_dim,
        num_blocks=num_blocks,
        dropout=dropout,
    )


def __getattr__(name: str) -> Any:
    if name in ("ResidualBlock", "DualResidualMLP"):
        residual_cls, dual_cls = _build_torch_adapter_classes()
        return residual_cls if name == "ResidualBlock" else dual_cls
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def release_vram(torch_module: Any | None = None) -> None:
    """Python çöp toplayıcısını ve varsa CUDA önbelleğini temizler."""
    gc.collect()
    torch_mod = torch_module
    if torch_mod is None:
        try:
            import torch as torch_mod
        except ImportError:
            return
    cuda = getattr(torch_mod, "cuda", None)
    if cuda is not None and callable(getattr(cuda, "is_available", None)):
        if cuda.is_available():
            empty_cache = getattr(cuda, "empty_cache", None)
            if callable(empty_cache):
                empty_cache()


def _resolve_adapter_files(adapter_repo_or_path: str) -> tuple[Path, Path | None]:
    """Adaptör ağırlık (model.safetensors) ve isteğe bağlı config.json yollarını bulur."""
    if _looks_like_local_path(adapter_repo_or_path):
        local_dir = Path(adapter_repo_or_path).expanduser()
        if local_dir.is_file():
            cfg = local_dir.with_name("config.json")
            return local_dir, (cfg if cfg.exists() else None)
        weights = local_dir / "model.safetensors"
        if not weights.exists():
            raise ModelLoadError(
                f"Yerel Gözcü-Bilge adaptör dosyası bulunamadı: {weights}"
            )
        cfg = local_dir / "config.json"
        return weights, (cfg if cfg.exists() else None)

    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        raise ModelLoadError(
            "Gözcü-Bilge v2 adaptörünü indirmek için `huggingface_hub` paketi gereklidir."
        ) from exc

    try:
        weights_str = hf_hub_download(
            repo_id=adapter_repo_or_path, filename="model.safetensors"
        )
    except Exception as exc:
        raise ModelLoadError(
            f"Gözcü-Bilge v2 adaptörü indirilemedi ({adapter_repo_or_path}): {exc}"
        ) from exc

    cfg_path: Path | None = None
    try:
        cfg_str = hf_hub_download(
            repo_id=adapter_repo_or_path, filename="config.json"
        )
        cfg_path = Path(cfg_str)
    except Exception:
        cfg_path = None

    return Path(weights_str), cfg_path


def _default_load_vision_backbone(
    backbone_name: str,
    device: str,
    dtype: Any,
) -> tuple[Any, Any]:
    """Yalnızca SigLIP görsel kulesini (SiglipVisionModel) ve PIL işlemcisini yükler."""
    try:
        from transformers import SiglipVisionModel
    except ImportError as exc:
        raise ModelLoadError(
            "SigLIP görsel modelini çalıştırmak için `transformers` paketi gereklidir."
        ) from exc

    processor: Any
    try:
        from transformers import SiglipImageProcessorPil

        processor = SiglipImageProcessorPil.from_pretrained(backbone_name)
    except Exception:
        from transformers import AutoImageProcessor

        processor = AutoImageProcessor.from_pretrained(backbone_name)

    try:
        vision_model = SiglipVisionModel.from_pretrained(
            backbone_name,
            dtype=dtype,
        )
    except TypeError:
        vision_model = SiglipVisionModel.from_pretrained(
            backbone_name,
            torch_dtype=dtype,
        )

    vision_model = vision_model.to(device)
    vision_model.eval()
    return vision_model, processor


def _default_open_rgb_image(path: Path) -> Any:
    try:
        from PIL import Image, ImageOps
    except ImportError as exc:
        raise ModelLoadError(
            "Görselleri okumak için `Pillow` paketi gereklidir."
        ) from exc

    with Image.open(path) as img:
        return ImageOps.exif_transpose(img).convert("RGB")


class GozcuVisionEmbedder:
    """alpsei/gozcu-bilge-v2 için 6 GB VRAM sınırına uygun tembel görsel embedder.

    - Görsel indekslerken yalnızca SigLIP görsel kulesi + DualResidualMLP yüklenir,
      iş biter bitmez SigLIP VRAM'den boşaltılır (`del` + `gc.collect()` + `torch.cuda.empty_cache()`).
    - Metinle görsel ararken SigLIP hiç yüklenmez; mevcut Bilge embedding +
      DualResidualMLP metin projeksiyonu (CPU üzerinde <1 ms) kullanılır.
    """

    def __init__(
        self,
        adapter_repo_or_path: str | Path = DEFAULT_VISION_ADAPTER,
        *,
        vision_backbone: str = DEFAULT_VISION_BACKBONE,
        device: str = "auto",
        dtype: str = "auto",
        batch_size: int = 8,
        dim: int = VISION_EMBEDDING_DIM,
        model_paths: Mapping[str, str] | None = None,
        _torch_module: Any | None = None,
        _adapter_loader: Callable[[], tuple[Any, dict[str, Any]]] | None = None,
        _vision_loader: Callable[[str, str, Any], tuple[Any, Any]] | None = None,
        _image_opener: Callable[[Path], Any] | None = None,
    ) -> None:
        if device not in VALID_DEVICES:
            raise ValueError(
                f"Geçersiz cihaz ayarı: {device!r}. Beklenen: auto, cpu, cuda veya mps."
            )
        if dtype not in VALID_DTYPES:
            raise ValueError(
                f"Geçersiz dtype ayarı: {dtype!r}. Beklenen: auto, float32 veya bfloat16."
            )
        if batch_size <= 0:
            raise ValueError("batch_size pozitif bir tam sayı olmalıdır.")
        if dim <= 0:
            raise ValueError("dim pozitif bir tam sayı olmalıdır.")

        if isinstance(adapter_repo_or_path, Path):
            resolved_adapter = str(adapter_repo_or_path.expanduser())
        elif adapter_repo_or_path.startswith("~"):
            resolved_adapter = str(Path(adapter_repo_or_path).expanduser())
        else:
            resolved_adapter = adapter_repo_or_path

        resolved_backbone = vision_backbone
        if model_paths:
            custom_gozcu = str(model_paths.get("gozcu", "")).strip()
            if custom_gozcu:
                cand_gozcu = Path(custom_gozcu).expanduser().resolve()
                if cand_gozcu.exists():
                    resolved_adapter = str(cand_gozcu)
            custom_siglip = str(model_paths.get("siglip", "")).strip()
            if custom_siglip:
                cand_siglip = Path(custom_siglip).expanduser().resolve()
                if cand_siglip.exists() and cand_siglip.is_dir():
                    resolved_backbone = str(cand_siglip)

        self.adapter_repo_or_path = resolved_adapter
        self.vision_backbone = resolved_backbone
        self._has_custom_backbone = _looks_like_local_path(resolved_backbone) or (
            resolved_backbone != DEFAULT_VISION_BACKBONE
        )
        self.device = device
        self.dtype = dtype
        self.batch_size = batch_size
        self.dim = dim

        self._torch_module = _torch_module
        self._adapter_loader = _adapter_loader
        self._vision_loader = _vision_loader
        self._image_opener = _image_opener

        self._adapter: Any | None = None
        self._adapter_config: dict[str, Any] = {}
        self._vision_model_loaded: bool = False
        self.resolved_device: str | None = None
        self.resolved_dtype: Any | None = None

    @property
    def is_adapter_loaded(self) -> bool:
        return self._adapter is not None

    @property
    def is_vision_loaded(self) -> bool:
        return self._vision_model_loaded

    def _get_torch(self) -> Any:
        if self._torch_module is not None:
            return self._torch_module
        try:
            import torch
        except ImportError as exc:
            raise ModelLoadError(
                "Gözcü-Bilge v2 görsel arama modeli için `torch` paketi gereklidir."
            ) from exc
        self._torch_module = torch
        return torch

    def load_adapter(self) -> Any:
        """DualResidualMLP adaptörünü tembel olarak yükler (varsayılan olarak CPU float32)."""
        if self._adapter is not None:
            return self._adapter

        if self._adapter_loader is not None:
            adapter, cfg = self._adapter_loader()
            self._adapter = adapter
            self._adapter_config = dict(cfg or {})
            proj_dim = self._adapter_config.get("proj_dim")
            if isinstance(proj_dim, int) and proj_dim > 0:
                self.dim = proj_dim
            backbone = self._adapter_config.get("vision_backbone")
            if (
                not self._has_custom_backbone
                and isinstance(backbone, str)
                and backbone.strip()
            ):
                self.vision_backbone = backbone.strip()
            return self._adapter

        torch_mod = self._get_torch()
        try:
            from safetensors.torch import load_file
        except ImportError as exc:
            raise ModelLoadError(
                "Gözcü-Bilge v2 adaptör ağırlıklarını okumak için `safetensors` paketi gereklidir."
            ) from exc

        weights_path, cfg_path = _resolve_adapter_files(self.adapter_repo_or_path)
        cfg: dict[str, Any] = {}
        if cfg_path is not None and cfg_path.exists():
            try:
                cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            except Exception:
                cfg = {}

        img_dim = int(cfg.get("img_dim", DEFAULT_IMG_DIM))
        txt_dim = int(cfg.get("txt_dim", DEFAULT_TXT_DIM))
        proj_dim = int(cfg.get("proj_dim", self.dim))
        num_blocks = int(cfg.get("num_blocks", DEFAULT_NUM_BLOCKS))
        dropout = float(cfg.get("dropout", DEFAULT_DROPOUT))
        backbone = cfg.get("vision_backbone")
        if (
            not self._has_custom_backbone
            and isinstance(backbone, str)
            and backbone.strip()
        ):
            self.vision_backbone = backbone.strip()

        adapter = create_dual_residual_mlp(
            img_dim=img_dim,
            txt_dim=txt_dim,
            proj_dim=proj_dim,
            num_blocks=num_blocks,
            dropout=dropout,
            torch_module=torch_mod,
        )
        state_dict = load_file(str(weights_path), device="cpu")
        adapter.load_state_dict(state_dict)
        adapter.eval()

        self.dim = proj_dim
        self._adapter_config = cfg
        self._adapter = adapter
        return adapter

    def unload_adapter(self) -> None:
        """Adaptörü bellekten serbest bırakır."""
        if self._adapter is not None:
            adapter = self._adapter
            self._adapter = None
            del adapter
        release_vram(self._torch_module)

    def encode_images(self, image_paths: Sequence[str | Path]) -> np.ndarray:
        """Görselleri SigLIP + görsel projeksiyonu ile vektörleştirir ve SigLIP'i VRAM'den boşaltır."""
        paths = [Path(p) for p in image_paths]
        if not paths:
            return np.empty((0, self.dim), dtype=np.float32)

        torch_mod = self._get_torch()
        resolved_device, resolved_dtype = resolve_device_and_dtype(
            self.device, self.dtype, torch_mod
        )
        self.resolved_device = resolved_device
        self.resolved_dtype = resolved_dtype

        adapter = self.load_adapter()
        vision_loader = self._vision_loader or _default_load_vision_backbone
        image_opener = self._image_opener or _default_open_rgb_image

        vision_model: Any | None = None
        processor: Any | None = None
        all_vectors: list[np.ndarray] = []

        try:
            vision_model, processor = vision_loader(
                self.vision_backbone, resolved_device, resolved_dtype
            )
            self._vision_model_loaded = True
            if hasattr(adapter, "to"):
                adapter.to(resolved_device)

            no_grad_ctx = torch_mod.no_grad()
            with no_grad_ctx:
                for start in range(0, len(paths), self.batch_size):
                    batch_paths = paths[start : start + self.batch_size]
                    pil_images = [image_opener(p) for p in batch_paths]
                    inputs = processor(images=pil_images, return_tensors="pt")
                    pixel_values = inputs["pixel_values"]
                    if hasattr(pixel_values, "to"):
                        pixel_values = pixel_values.to(
                            device=resolved_device, dtype=resolved_dtype
                        )

                    outputs = vision_model(pixel_values=pixel_values)
                    pooled = (
                        outputs.pooler_output
                        if hasattr(outputs, "pooler_output")
                        and outputs.pooler_output is not None
                        else outputs[1]
                    )
                    if hasattr(pooled, "float"):
                        pooled = pooled.float()

                    projected = adapter.encode_image(pooled)
                    if hasattr(projected, "detach"):
                        projected = projected.detach()
                    if hasattr(projected, "cpu"):
                        projected = projected.cpu()
                    if hasattr(projected, "numpy"):
                        batch_np = projected.numpy()
                    else:
                        batch_np = np.asarray(projected, dtype=np.float32)
                    all_vectors.append(np.asarray(batch_np, dtype=np.float32))

                    del pil_images, inputs, pixel_values, outputs, pooled, projected
        finally:
            if adapter is not None and hasattr(adapter, "to"):
                try:
                    adapter.to("cpu")
                except Exception:
                    pass
            if vision_model is not None:
                del vision_model
            if processor is not None:
                del processor
            self._vision_model_loaded = False
            release_vram(torch_mod)

        stacked = np.concatenate(all_vectors, axis=0)
        return _normalize_float32(stacked, self.dim)

    def encode_text_query(
        self,
        texts: list[str],
        text_embedder: Embedder,
    ) -> np.ndarray:
        """Türkçe sorguyu mevcut Bilge embedder + DualResidualMLP metin projeksiyonu ile vektörleştirir."""
        if not texts:
            return np.empty((0, self.dim), dtype=np.float32)

        raw_text_vecs = text_embedder.encode_query(texts)
        torch_mod = self._get_torch()
        adapter = self.load_adapter()
        if hasattr(adapter, "to"):
            adapter.to("cpu")

        with torch_mod.no_grad():
            tensor = torch_mod.as_tensor(
                np.asarray(raw_text_vecs, dtype=np.float32),
                dtype=torch_mod.float32,
                device="cpu",
            )
            projected = adapter.encode_text(tensor)
            if hasattr(projected, "detach"):
                projected = projected.detach()
            if hasattr(projected, "cpu"):
                projected = projected.cpu()
            if hasattr(projected, "numpy"):
                arr = projected.numpy()
            else:
                arr = np.asarray(projected, dtype=np.float32)

        return _normalize_float32(arr, self.dim)


class FakeVisionEmbedder:
    """Testler için deterministik 768-boyutlu sahte görsel embedder (ağ/GPU gerektirmez)."""

    def __init__(self, dim: int = VISION_EMBEDDING_DIM) -> None:
        if dim <= 0:
            raise ValueError("dim pozitif bir tam sayı olmalıdır.")
        self.dim = dim
        self.encode_images_calls: list[list[Path]] = []
        self.encode_text_calls: list[list[str]] = []

    def encode_images(self, image_paths: Sequence[str | Path]) -> np.ndarray:
        paths = [Path(p) for p in image_paths]
        self.encode_images_calls.append(paths)
        if not paths:
            return np.empty((0, self.dim), dtype=np.float32)
        # Dosya adını/kök adını tokenlaştırarak deterministik ama anlam eşleştirilebilir vektör üret
        vecs = [self._encode_text_like(p.stem.replace("_", " ").replace("-", " ")) for p in paths]
        return np.stack(vecs, axis=0).astype(np.float32, copy=False)

    def encode_text_query(
        self, texts: list[str], text_embedder: Embedder
    ) -> np.ndarray:
        self.encode_text_calls.append(list(texts))
        if not texts:
            return np.empty((0, self.dim), dtype=np.float32)
        # text_embedder çağrısını doğrula (sözleşme uyumu)
        _ = text_embedder.encode_query(texts)
        vecs = [self._encode_text_like(text) for text in texts]
        return np.stack(vecs, axis=0).astype(np.float32, copy=False)

    def _encode_text_like(self, text: str) -> np.ndarray:
        folded = (
            text.lower()
            .replace("ç", "c")
            .replace("ğ", "g")
            .replace("ı", "i")
            .replace("i̇", "i")
            .replace("ö", "o")
            .replace("ş", "s")
            .replace("ü", "u")
        )
        tokens = _TOKEN_RE.findall(folded)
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
