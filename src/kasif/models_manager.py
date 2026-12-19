"""Kâşif model durumu tespiti, yerel klasör doğrulama ve Hugging Face indirme yöneticisi."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import time
from typing import Any, Callable, Mapping, Sequence

from kasif.config import (
    DEFAULT_MODEL_NAME,
    DEFAULT_VISION_ADAPTER,
    DEFAULT_VISION_BACKBONE,
    KasifConfig,
)
from kasif.embed import _is_gated_or_auth_error, _looks_like_local_path

WEIGHT_SUFFIXES = frozenset({".safetensors", ".bin", ".pt", ".pth", ".onnx"})
INDEX_FILENAMES = frozenset(
    {
        "config.json",
        "model.safetensors.index.json",
        "pytorch_model.bin.index.json",
    }
)


@dataclass(frozen=True)
class ModelSpec:
    """Yönetilen tek bir yapay zekâ modelinin tanımı."""

    id: str
    name: str
    repo_id: str
    required: bool
    category: str
    description: str
    estimated_size_mb: int
    estimated_size_label: str
    gated: bool = False


MODEL_SPECS: tuple[ModelSpec, ...] = (
    ModelSpec(
        id="bilge",
        name="BİLGE Metin Embedding (1B)",
        repo_id=DEFAULT_MODEL_NAME,
        required=True,
        category="Metin Arama",
        description="Türkçe belge, kod ve sohbet RAG araması için zorunlu metin embedding modeli.",
        estimated_size_mb=2600,
        estimated_size_label="~2,6 GB",
        gated=True,
    ),
    ModelSpec(
        id="siglip",
        name="SigLIP Görsel Omurga (so400m)",
        repo_id=DEFAULT_VISION_BACKBONE,
        required=False,
        category="Görsel Arama",
        description="Yerel görselleri vektörleştirmek için kullanılan görsel omurga (isteğe bağlı).",
        estimated_size_mb=1650,
        estimated_size_label="~1,6 GB",
        gated=False,
    ),
    ModelSpec(
        id="gozcu",
        name="Gözcü-Bilge v2 Adaptörü",
        repo_id=DEFAULT_VISION_ADAPTER,
        required=False,
        category="Görsel Arama",
        description="Türkçe sorguları SigLIP görsel uzayına bağlayan 768 boyutlu DualResidualMLP adaptörü.",
        estimated_size_mb=35,
        estimated_size_label="~35 MB",
        gated=False,
    ),
)

MODEL_SPECS_BY_ID: dict[str, ModelSpec] = {spec.id: spec for spec in MODEL_SPECS}


@dataclass(frozen=True)
class ModelStatus:
    """Tek bir modelin anlık kurulum durumu."""

    id: str
    name: str
    repo_id: str
    required: bool
    category: str
    description: str
    estimated_size_mb: int
    estimated_size_label: str
    gated: bool
    installed: bool
    source: str  # "custom" | "cache" | "missing"
    path: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "repo_id": self.repo_id,
            "required": self.required,
            "category": self.category,
            "description": self.description,
            "estimated_size_mb": self.estimated_size_mb,
            "estimated_size_label": self.estimated_size_label,
            "gated": self.gated,
            "installed": self.installed,
            "source": self.source,
            "path": self.path,
        }


def get_model_spec(model_id: str) -> ModelSpec:
    spec = MODEL_SPECS_BY_ID.get(model_id)
    if spec is None:
        valid = ", ".join(MODEL_SPECS_BY_ID.keys())
        raise ValueError(f"Bilinmeyen model kimliği: {model_id!r}. Geçerli değerler: {valid}.")
    return spec


def has_weight_files(directory: Path) -> bool:
    """Klasörde gerçek model ağırlık dosyası (*.safetensors, *.bin vb.) var mı kontrol eder."""
    if not directory.exists() or not directory.is_dir():
        return False
    try:
        for entry in directory.iterdir():
            if not entry.is_file():
                continue
            name_lower = entry.name.lower()
            if name_lower in ("model.safetensors.index.json", "pytorch_model.bin.index.json"):
                return True
            if entry.suffix.lower() in WEIGHT_SUFFIXES:
                return True
    except OSError:
        return False
    return False


def has_model_artifacts(directory: Path) -> bool:
    """Klasörde config.json veya ağırlık dosyası (*.safetensors, *.bin vb.) var mı kontrol eder."""
    if not directory.exists() or not directory.is_dir():
        return False
    try:
        for entry in directory.iterdir():
            if not entry.is_file():
                continue
            name_lower = entry.name.lower()
            if name_lower in INDEX_FILENAMES:
                return True
            if entry.suffix.lower() in WEIGHT_SUFFIXES:
                return True
    except OSError:
        return False
    return False


def validate_local_model_dir(model_id: str, raw_path: str | Path) -> Path:
    """Kullanıcının seçtiği yerel model klasörünü doğrular ve çözümlenmiş yolu döndürür."""
    spec = get_model_spec(model_id)
    text = str(raw_path).strip()
    if not text:
        raise ValueError("Model klasör yolu boş olamaz.")

    target = Path(text).expanduser().resolve()
    if not target.exists():
        raise FileNotFoundError(f"Seçilen klasör bulunamadı: {target}")
    if not target.is_dir():
        raise ValueError(f"Seçilen yol bir klasör olmalıdır: {target}")
    if not has_model_artifacts(target):
        raise ValueError(
            f"Seçilen klasörde '{spec.name}' için geçerli model dosyası bulunamadı "
            f"(config.json veya ağırlık dosyası eksik): {target}"
        )
    return target


def _default_hf_cache_lookup(repo_id: str) -> str | None:
    """Varsayılan Hugging Face önbelleğinde model snapshot'ı varsa yerel yolunu döndürür."""
    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        return None

    try:
        cached = snapshot_download(repo_id=repo_id, local_files_only=True)
    except Exception:
        return None

    cached_path = Path(cached)
    # Yalnızca config.json inmiş yarım önbellekleri kurulu sayma; ağırlık dosyası ara
    if has_weight_files(cached_path):
        return str(cached_path.resolve())
    return None


def _config_local_path_for_model(
    model_id: str, config: KasifConfig | None
) -> str | None:
    if config is None:
        return None
    if model_id == "bilge":
        candidate = config.model.name
    elif model_id == "siglip":
        candidate = config.vision.vision_backbone
    elif model_id == "gozcu":
        candidate = config.vision.adapter
    else:
        return None

    if candidate and _looks_like_local_path(candidate):
        return candidate
    return None


def get_model_status(
    model_id: str,
    *,
    model_paths: Mapping[str, str] | None = None,
    config: KasifConfig | None = None,
    cache_lookup: Callable[[str], str | None] | None = None,
) -> ModelStatus:
    """Tek bir modelin özel yol, kasif.toml yerel yolu ve HF önbellek durumunu kontrol eder."""
    spec = get_model_spec(model_id)
    paths_map = model_paths or {}

    # 1. Önce chat_settings.json içindeki özel model_paths yolunu kontrol et
    custom_raw = str(paths_map.get(model_id, "")).strip()
    if custom_raw:
        custom_path = Path(custom_raw).expanduser().resolve()
        if has_model_artifacts(custom_path):
            return ModelStatus(
                id=spec.id,
                name=spec.name,
                repo_id=spec.repo_id,
                required=spec.required,
                category=spec.category,
                description=spec.description,
                estimated_size_mb=spec.estimated_size_mb,
                estimated_size_label=spec.estimated_size_label,
                gated=spec.gated,
                installed=True,
                source="custom",
                path=str(custom_path),
            )

    # 2. kasif.toml içinde doğrudan yerel bir klasör yolu verilmişse onu kontrol et
    cfg_local = _config_local_path_for_model(model_id, config)
    if cfg_local:
        cfg_path = Path(cfg_local).expanduser().resolve()
        if has_model_artifacts(cfg_path):
            return ModelStatus(
                id=spec.id,
                name=spec.name,
                repo_id=spec.repo_id,
                required=spec.required,
                category=spec.category,
                description=spec.description,
                estimated_size_mb=spec.estimated_size_mb,
                estimated_size_label=spec.estimated_size_label,
                gated=spec.gated,
                installed=True,
                source="custom",
                path=str(cfg_path),
            )

    # 3. Varsayılan Hugging Face önbelleğini (local_files_only=True) kontrol et
    lookup = cache_lookup or _default_hf_cache_lookup
    cached_path = lookup(spec.repo_id)
    if cached_path:
        return ModelStatus(
            id=spec.id,
            name=spec.name,
            repo_id=spec.repo_id,
            required=spec.required,
            category=spec.category,
            description=spec.description,
            estimated_size_mb=spec.estimated_size_mb,
            estimated_size_label=spec.estimated_size_label,
            gated=spec.gated,
            installed=True,
            source="cache",
            path=cached_path,
        )

    return ModelStatus(
        id=spec.id,
        name=spec.name,
        repo_id=spec.repo_id,
        required=spec.required,
        category=spec.category,
        description=spec.description,
        estimated_size_mb=spec.estimated_size_mb,
        estimated_size_label=spec.estimated_size_label,
        gated=spec.gated,
        installed=False,
        source="missing",
        path="",
    )


def get_all_models_status(
    *,
    model_paths: Mapping[str, str] | None = None,
    config: KasifConfig | None = None,
    cache_lookup: Callable[[str], str | None] | None = None,
) -> dict[str, Any]:
    """3 modelin kurulum durumunu, zorunlu ve görsel hazırlık özetleriyle döndürür."""
    statuses = [
        get_model_status(
            spec.id,
            model_paths=model_paths,
            config=config,
            cache_lookup=cache_lookup,
        )
        for spec in MODEL_SPECS
    ]
    missing_required = [s.id for s in statuses if s.required and not s.installed]
    vision_ids = {"siglip", "gozcu"}
    vision_ready = all(s.installed for s in statuses if s.id in vision_ids)
    return {
        "models": [s.to_dict() for s in statuses],
        "required_ready": len(missing_required) == 0,
        "vision_ready": vision_ready,
        "missing_required": missing_required,
    }


def resolve_effective_model_source(
    model_id: str,
    fallback: str,
    *,
    model_paths: Mapping[str, str] | None = None,
) -> str:
    """model_paths içinde geçerli bir özel yerel yol varsa onu, yoksa varsayılan değeri döndürür."""
    if model_paths:
        raw = str(model_paths.get(model_id, "")).strip()
        if raw:
            candidate = Path(raw).expanduser().resolve()
            if has_model_artifacts(candidate):
                return str(candidate)
    return fallback


def _format_download_error(spec: ModelSpec, exc: Exception) -> RuntimeError:
    if spec.gated and _is_gated_or_auth_error(exc):
        return RuntimeError(
            f"'{spec.repo_id}' indirilemedi (lisans/yetkilendirme gerekli). "
            "Hugging Face model sayfasından lisans onayı verip `huggingface-cli login` "
            "yapabilir veya modeli daha önce indirdiyseniz 'Klasör Seç' ile yerel yolu gösterebilirsiniz."
        )
    return RuntimeError(f"{spec.name} indirilemedi ({spec.repo_id}): {exc}")


def download_model(
    model_id: str,
    *,
    on_progress: Callable[[dict[str, Any]], None] | None = None,
    downloader: Callable[..., str] | None = None,
) -> str:
    """Seçilen modeli Hugging Face'den indirir ve byte/dosya ilerlemesini geri çağırır."""
    spec = get_model_spec(model_id)

    def _emit(
        percent: int,
        downloaded_mb: float,
        total_mb: float,
        status: str,
    ) -> None:
        if on_progress is not None:
            on_progress(
                {
                    "model": spec.id,
                    "percent": max(0, min(100, int(percent))),
                    "downloaded_mb": round(max(0.0, float(downloaded_mb)), 1),
                    "total_mb": round(max(0.0, float(total_mb)), 1),
                    "status": status,
                }
            )

    _emit(0, 0.0, float(spec.estimated_size_mb), f"{spec.name} hazırlanıyor…")

    if downloader is not None:
        try:
            result_path = downloader(spec.repo_id, on_progress=on_progress)
        except Exception as exc:
            raise _format_download_error(spec, exc) from exc
        _emit(
            100,
            float(spec.estimated_size_mb),
            float(spec.estimated_size_mb),
            f"{spec.name} indirildi.",
        )
        return str(result_path)

    try:
        from huggingface_hub import snapshot_download
        from huggingface_hub.utils import tqdm as hf_base_tqdm
    except ImportError as exc:
        raise RuntimeError(
            "Model indirmek için `huggingface_hub` paketi gereklidir."
        ) from exc

    state = {
        "last_emit": 0.0,
        "last_pct": -1,
        "saw_bytes": False,
        "downloaded_bytes": 0,
        "total_bytes": 0,
    }

    class _SSEProgressTqdm(hf_base_tqdm):  # type: ignore[misc]
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            self._is_byte_bar = kwargs.get("unit") == "B"
            self._bar_name = str(kwargs.get("name", ""))
            kwargs["disable"] = False
            super().__init__(*args, **kwargs)

        def display(self, msg: Any = None, pos: Any = None) -> None:
            # Terminal çıktısını kirletme; ilerlemeyi SSE geri çağrısına aktar
            pass

        def _report(self, force: bool = False) -> None:
            now = time.monotonic()
            total = self.total or 0
            current = self.n or 0

            if self._is_byte_bar:
                # Yalnızca birincil indirme / yeniden yapılandırma bayt çubuğunu izle
                if (
                    self._bar_name
                    and self._bar_name.endswith(".transfer")
                    and state["downloaded_bytes"] > current
                ):
                    return
                if total > 0:
                    state["saw_bytes"] = True
                    state["downloaded_bytes"] = max(int(current), state["downloaded_bytes"])
                    state["total_bytes"] = max(int(total), state["total_bytes"])
                    dl_mb = state["downloaded_bytes"] / (1024.0 * 1024.0)
                    tot_mb = state["total_bytes"] / (1024.0 * 1024.0)
                    pct = min(99, int(round((state["downloaded_bytes"] / state["total_bytes"]) * 100)))
                    if force or pct != state["last_pct"] or (now - state["last_emit"]) >= 0.25:
                        state["last_emit"] = now
                        state["last_pct"] = pct
                        _emit(pct, dl_mb, tot_mb, f"{spec.name} indiriliyor…")
            elif not state["saw_bytes"] and total > 0:
                pct = min(99, int(round((current / total) * 100)))
                if force or pct != state["last_pct"] or (now - state["last_emit"]) >= 0.25:
                    state["last_emit"] = now
                    state["last_pct"] = pct
                    est_tot = float(spec.estimated_size_mb)
                    _emit(
                        pct,
                        est_tot * (pct / 100.0),
                        est_tot,
                        f"{spec.name} dosyaları indiriliyor ({int(current)}/{int(total)})…",
                    )

        def update(self, n: float | None = 1) -> bool | None:
            res = super().update(n)
            self._report()
            return res

        def refresh(self, nolock: bool = False, lock_args: Any = None) -> bool:
            res = super().refresh(nolock=nolock, lock_args=lock_args)
            self._report()
            return res

        def close(self) -> None:
            self._report(force=True)
            super().close()

    try:
        local_dir = snapshot_download(
            repo_id=spec.repo_id,
            tqdm_class=_SSEProgressTqdm,
        )
    except Exception as exc:
        raise _format_download_error(spec, exc) from exc

    final_mb = (
        state["total_bytes"] / (1024.0 * 1024.0)
        if state["total_bytes"] > 0
        else float(spec.estimated_size_mb)
    )
    _emit(100, final_mb, final_mb, f"{spec.name} hazır.")
    return str(Path(local_dir).resolve())


def normalize_model_ids(models: Sequence[str]) -> list[str]:
    """İndirme isteğindeki model kimliklerini doğrular ve sırasını koruyarak tekilleştirir."""
    seen: set[str] = set()
    ordered: list[str] = []
    for raw in models:
        mid = str(raw).strip().lower()
        get_model_spec(mid)
        if mid not in seen:
            seen.add(mid)
            ordered.append(mid)
    if not ordered:
        raise ValueError("İndirilecek en az bir model seçilmelidir.")
    return ordered
