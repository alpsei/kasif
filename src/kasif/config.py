"""kasif.toml yapılandırma dosyası okuyucu, varsayılan ayarlar ve güvenli yol yönetimi."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import shutil
import sys
from typing import Any, Sequence

if sys.version_info >= (3, 11):
    import tomllib
else:  # pragma: no cover
    import tomli as tomllib

DEFAULT_MODEL_NAME = "BILGEM-AI/Bilge-embedding-1B"
DEFAULT_VISION_ADAPTER = "alpsei/gozcu-bilge-v2"
DEFAULT_VISION_BACKBONE = "google/siglip-so400m-patch14-384"
DEFAULT_DB_PATH = "~/.kasif/index.db"
VALID_DEVICES = frozenset({"auto", "cpu", "cuda", "mps"})
VALID_DTYPES = frozenset({"auto", "float32", "bfloat16"})


@dataclass(frozen=True)
class ModelConfig:
    """Embedding modeli ayarları."""

    name: str = DEFAULT_MODEL_NAME
    device: str = "auto"
    dtype: str = "auto"


@dataclass(frozen=True)
class IndexConfig:
    """İndekslenecek klasör/dosya yolları ve SQLite veritabanı yolu."""

    folders: tuple[Path, ...] = field(default_factory=lambda: (Path.cwd().resolve(),))
    db: Path = field(default_factory=lambda: Path(DEFAULT_DB_PATH).expanduser())


@dataclass(frozen=True)
class ChunkConfig:
    """Belge parçalama ayarları."""

    min_words: int = 200
    max_words: int = 400
    overlap_words: int = 40


@dataclass(frozen=True)
class SearchConfig:
    """Arama çıktı ayarları."""

    default_k: int = 5
    max_snippet_chars: int = 400


@dataclass(frozen=True)
class VisionConfig:
    """Gözcü-Bilge v2 görsel arama modeli ayarları."""

    adapter: str = DEFAULT_VISION_ADAPTER
    vision_backbone: str = DEFAULT_VISION_BACKBONE
    device: str = "auto"
    dtype: str = "auto"
    batch_size: int = 8


@dataclass(frozen=True)
class KasifConfig:
    """Kâşif'in tüm yapılandırma ayarları."""

    model: ModelConfig = field(default_factory=ModelConfig)
    index: IndexConfig = field(default_factory=IndexConfig)
    chunk: ChunkConfig = field(default_factory=ChunkConfig)
    search: SearchConfig = field(default_factory=SearchConfig)
    vision: VisionConfig = field(default_factory=VisionConfig)


def _resolve_path(raw: str, base_dir: Path) -> Path:
    path = Path(raw).expanduser()
    if not path.is_absolute():
        path = base_dir / path
    return path.resolve()


def _path_key(path: Path) -> str:
    return os.path.normcase(str(path.resolve()))


def _parse_model(section: dict[str, Any]) -> ModelConfig:
    name = str(section.get("name", DEFAULT_MODEL_NAME))
    device = str(section.get("device", "auto"))
    dtype = str(section.get("dtype", "auto"))

    if device not in VALID_DEVICES:
        raise ValueError(
            f"Geçersiz cihaz ayarı: {device!r}. Beklenen: auto, cpu, cuda veya mps."
        )
    if dtype not in VALID_DTYPES:
        raise ValueError(
            f"Geçersiz dtype ayarı: {dtype!r}. Beklenen: auto, float32 veya bfloat16."
        )
    return ModelConfig(name=name, device=device, dtype=dtype)


def _parse_index(section: dict[str, Any], base_dir: Path) -> IndexConfig:
    raw_folders = section.get("folders")
    if raw_folders is None:
        folders = (base_dir.resolve(),)
    else:
        if not isinstance(raw_folders, list) or not all(
            isinstance(item, str) for item in raw_folders
        ):
            raise ValueError("index.folders bir klasör/dosya yolu listesi olmalıdır.")
        folders = tuple(_resolve_path(item, base_dir) for item in raw_folders)

    raw_db = section.get("db", DEFAULT_DB_PATH)
    if raw_db == ":memory:":
        db = Path(":memory:")
    else:
        db = _resolve_path(str(raw_db), base_dir)

    return IndexConfig(folders=folders, db=db)


def _parse_chunk(section: dict[str, Any]) -> ChunkConfig:
    min_words = int(section.get("min_words", 200))
    max_words = int(section.get("max_words", 400))
    overlap_words = int(section.get("overlap_words", 40))

    if min_words <= 0 or max_words < min_words:
        raise ValueError(
            "chunk.min_words pozitif olmalı ve chunk.max_words >= chunk.min_words olmalıdır."
        )
    if overlap_words < 0 or overlap_words >= max_words:
        raise ValueError(
            "chunk.overlap_words 0 ile chunk.max_words arasında olmalıdır."
        )
    return ChunkConfig(
        min_words=min_words,
        max_words=max_words,
        overlap_words=overlap_words,
    )


def _parse_search(section: dict[str, Any]) -> SearchConfig:
    default_k = int(section.get("default_k", 5))
    max_snippet_chars = int(section.get("max_snippet_chars", 400))

    if default_k <= 0:
        raise ValueError("search.default_k pozitif bir tam sayı olmalıdır.")
    if max_snippet_chars <= 0:
        raise ValueError("search.max_snippet_chars pozitif bir tam sayı olmalıdır.")
    return SearchConfig(default_k=default_k, max_snippet_chars=max_snippet_chars)


def _parse_vision(section: dict[str, Any]) -> VisionConfig:
    adapter = str(section.get("adapter", DEFAULT_VISION_ADAPTER))
    vision_backbone = str(section.get("vision_backbone", DEFAULT_VISION_BACKBONE))
    device = str(section.get("device", "auto"))
    dtype = str(section.get("dtype", "auto"))
    batch_size = int(section.get("batch_size", 8))

    if device not in VALID_DEVICES:
        raise ValueError(
            f"Geçersiz görsel cihaz ayarı: {device!r}. Beklenen: auto, cpu, cuda veya mps."
        )
    if dtype not in VALID_DTYPES:
        raise ValueError(
            f"Geçersiz görsel dtype ayarı: {dtype!r}. Beklenen: auto, float32 veya bfloat16."
        )
    if batch_size <= 0:
        raise ValueError("vision.batch_size pozitif bir tam sayı olmalıdır.")
    return VisionConfig(
        adapter=adapter,
        vision_backbone=vision_backbone,
        device=device,
        dtype=dtype,
        batch_size=batch_size,
    )


def load_config(path: str | Path | None = None) -> KasifConfig:
    """kasif.toml dosyasını okur; dosya yoksa mantıklı varsayılanları döndürür."""
    config_path = Path(path) if path is not None else Path("kasif.toml")
    if not config_path.exists():
        return KasifConfig()

    raw_text = config_path.read_text(encoding="utf-8")
    data = tomllib.loads(raw_text)
    base_dir = config_path.resolve().parent

    return KasifConfig(
        model=_parse_model(data.get("model", {})),
        index=_parse_index(data.get("index", {}), base_dir),
        chunk=_parse_chunk(data.get("chunk", {})),
        search=_parse_search(data.get("search", {})),
        vision=_parse_vision(data.get("vision", {})),
    )


def _format_toml_value(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return str(value)
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, list):
        if not value:
            return "[]"
        if all(isinstance(item, str) for item in value):
            items = ",\n".join(f"    {json.dumps(item, ensure_ascii=False)}" for item in value)
            return f"[\n{items},\n]"
        inner = ", ".join(_format_toml_value(item) for item in value)
        return f"[{inner}]"
    raise TypeError(f"TOML olarak yazılamayan değer türü: {type(value).__name__}")


def _dump_toml(data: dict[str, Any]) -> str:
    lines: list[str] = []
    preferred_order = ("model", "index", "chunk", "search")

    # Kök seviye skaler anahtarlar varsa en üste yaz
    for key, val in data.items():
        if not isinstance(val, dict):
            lines.append(f"{key} = {_format_toml_value(val)}")
    if lines:
        lines.append("")

    ordered_sections = [s for s in preferred_order if isinstance(data.get(s), dict)]
    extra_sections = [
        k for k, v in data.items() if isinstance(v, dict) and k not in preferred_order
    ]

    for section in [*ordered_sections, *extra_sections]:
        lines.append(f"[{section}]")
        for key, val in data[section].items():
            lines.append(f"{key} = {_format_toml_value(val)}")
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def _default_raw_data() -> dict[str, Any]:
    return {
        "model": {
            "name": DEFAULT_MODEL_NAME,
            "device": "auto",
            "dtype": "auto",
        },
        "index": {
            "folders": [],
            "db": DEFAULT_DB_PATH,
        },
        "chunk": {
            "min_words": 200,
            "max_words": 400,
            "overlap_words": 40,
        },
        "search": {
            "default_k": 5,
            "max_snippet_chars": 400,
        },
    }


def ensure_config_file(
    config_path: str | Path = "kasif.toml",
    *,
    example_path: str | Path | None = None,
) -> Path:
    """kasif.toml yoksa kasif.toml.example'dan veya varsayılanlardan oluşturur."""
    target = Path(config_path)
    if target.exists():
        return target

    target.parent.mkdir(parents=True, exist_ok=True)
    candidate_example = (
        Path(example_path)
        if example_path is not None
        else target.with_name("kasif.toml.example")
    )
    if candidate_example.exists() and candidate_example.is_file():
        shutil.copyfile(candidate_example, target)
    else:
        target.write_text(_dump_toml(_default_raw_data()), encoding="utf-8")
    return target


def _read_raw_config(config_path: Path) -> dict[str, Any]:
    raw_text = config_path.read_text(encoding="utf-8")
    data = tomllib.loads(raw_text)
    if not isinstance(data.get("index"), dict):
        data["index"] = {}
    return data


def yollari_kaydet(
    paths: Sequence[str | Path],
    config_path: str | Path = "kasif.toml",
) -> list[Path]:
    """Taranacak yol listesini diğer tüm ayarları koruyarak kasif.toml'a kaydeder."""
    target_cfg = ensure_config_file(config_path)
    data = _read_raw_config(target_cfg)
    base_dir = target_cfg.resolve().parent

    unique_paths: list[Path] = []
    seen_keys: set[str] = set()
    for raw in paths:
        resolved = _resolve_path(str(raw), base_dir)
        key = _path_key(resolved)
        if key in seen_keys:
            continue
        seen_keys.add(key)
        unique_paths.append(resolved)

    data["index"]["folders"] = [str(p) for p in unique_paths]
    target_cfg.write_text(_dump_toml(data), encoding="utf-8")
    return unique_paths


def yol_ekle(
    target: str | Path,
    config_path: str | Path = "kasif.toml",
) -> tuple[bool, list[Path]]:
    """Diskte var olan klasör veya tekil dosya yolunu kasif.toml'a ekler.

    Dönüş: (eklendi_mi, guncel_yollar). Yol zaten varsa False döner.
    """
    resolved_target = Path(target).expanduser().resolve()
    if not resolved_target.exists():
        raise FileNotFoundError(f"Eklenecek yol diskte bulunamadı: {resolved_target}")

    cfg_file = ensure_config_file(config_path)
    data = _read_raw_config(cfg_file)
    base_dir = cfg_file.resolve().parent

    existing_raw = data["index"].get("folders", [])
    existing_paths = [_resolve_path(str(item), base_dir) for item in existing_raw]
    existing_keys = {_path_key(p) for p in existing_paths}

    if _path_key(resolved_target) in existing_keys:
        return False, existing_paths

    updated = yollari_kaydet([*existing_paths, resolved_target], cfg_file)
    return True, updated


def yol_cikar(
    target: str | Path,
    config_path: str | Path = "kasif.toml",
) -> tuple[bool, list[Path]]:
    """Belirtilen klasör veya dosya yolunu kasif.toml listesinden çıkarır.

    Dönüş: (cikarildi_mi, guncel_yollar).
    """
    cfg_file = Path(config_path)
    if not cfg_file.exists():
        return False, []

    data = _read_raw_config(cfg_file)
    base_dir = cfg_file.resolve().parent

    existing_raw = data["index"].get("folders", [])
    existing_paths = [_resolve_path(str(item), base_dir) for item in existing_raw]

    target_resolved = _resolve_path(str(target), base_dir)
    target_key = _path_key(target_resolved)
    target_raw_norm = os.path.normcase(str(target))

    remaining: list[Path] = []
    removed = False
    for raw_item, resolved_item in zip(existing_raw, existing_paths):
        if (
            _path_key(resolved_item) == target_key
            or os.path.normcase(str(raw_item)) == target_raw_norm
        ):
            removed = True
            continue
        remaining.append(resolved_item)

    if not removed:
        return False, existing_paths

    updated = yollari_kaydet(remaining, cfg_file)
    return True, updated
