"""Model Yöneticisi (models_manager.py), model_paths kalıcılığı ve FastAPI uç nokta testleri."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient
import pytest

from kasif.api import create_api_app
from kasif.chat_store import ChatSettings, load_chat_settings, save_chat_settings
from kasif.embed import BilgeEmbedder, FakeEmbedder
from kasif.models_manager import (
    get_all_models_status,
    get_model_status,
    resolve_effective_model_source,
    validate_local_model_dir,
)
from kasif.providers.registry import ProviderRegistry
from kasif.vision import GozcuVisionEmbedder


def _parse_sse(raw: str) -> list[tuple[str, dict[str, Any]]]:
    events: list[tuple[str, dict[str, Any]]] = []
    event_name = "message"
    data_lines: list[str] = []
    for line in raw.splitlines():
        if not line.strip():
            if data_lines:
                events.append((event_name, json.loads("\n".join(data_lines))))
            event_name = "message"
            data_lines = []
            continue
        if line.startswith("event:"):
            event_name = line[6:].strip()
        elif line.startswith("data:"):
            data_lines.append(line[5:].strip())
    if data_lines:
        events.append((event_name, json.loads("\n".join(data_lines))))
    return events


def _make_fake_model_dir(base: Path, name: str, filename: str = "config.json") -> Path:
    folder = base / name
    folder.mkdir(parents=True, exist_ok=True)
    if filename.endswith(".json"):
        (folder / filename).write_text('{"model_type": "fake"}', encoding="utf-8")
    else:
        (folder / filename).write_bytes(b"fake-weights")
    return folder


def test_validate_local_model_dir_accepts_artifacts_and_rejects_invalid(tmp_path: Path) -> None:
    valid_cfg = _make_fake_model_dir(tmp_path, "bilge_local", "config.json")
    valid_weights = _make_fake_model_dir(tmp_path, "gozcu_local", "model.safetensors")
    empty_dir = tmp_path / "bos_klasor"
    empty_dir.mkdir()
    not_a_dir = tmp_path / "dosya.txt"
    not_a_dir.write_text("merhaba", encoding="utf-8")

    assert validate_local_model_dir("bilge", valid_cfg) == valid_cfg.resolve()
    assert validate_local_model_dir("gozcu", valid_weights) == valid_weights.resolve()

    with pytest.raises(ValueError):
        validate_local_model_dir("bilge", empty_dir)
    with pytest.raises(ValueError):
        validate_local_model_dir("siglip", not_a_dir)
    with pytest.raises(FileNotFoundError):
        validate_local_model_dir("bilge", tmp_path / "olmayan_klasor")
    with pytest.raises(ValueError):
        validate_local_model_dir("bilinmeyen_model", valid_cfg)


def test_models_status_detection_priority_and_chat_settings_persistence(tmp_path: Path) -> None:
    bilge_dir = _make_fake_model_dir(tmp_path, "bilge_custom", "config.json")
    gozcu_cache = _make_fake_model_dir(tmp_path, "gozcu_hf_cache", "model.safetensors")

    # 1. Hiçbir model yokken
    empty_status = get_all_models_status(model_paths={}, cache_lookup=lambda _: None)
    assert empty_status["required_ready"] is False
    assert empty_status["vision_ready"] is False
    assert empty_status["missing_required"] == ["bilge"]
    assert all(m["source"] == "missing" and m["installed"] is False for m in empty_status["models"])

    # 2. bilge özel klasörde, gozcu HF önbelleğinde, siglip eksik
    fake_cache = {"alpsei/gozcu-bilge-v2": str(gozcu_cache.resolve())}
    mixed = get_all_models_status(
        model_paths={"bilge": str(bilge_dir)},
        cache_lookup=lambda repo: fake_cache.get(repo),
    )
    by_id = {m["id"]: m for m in mixed["models"]}
    assert mixed["required_ready"] is True
    assert mixed["vision_ready"] is False
    assert by_id["bilge"]["installed"] is True
    assert by_id["bilge"]["source"] == "custom"
    assert by_id["bilge"]["path"] == str(bilge_dir.resolve())
    assert by_id["gozcu"]["installed"] is True
    assert by_id["gozcu"]["source"] == "cache"
    assert by_id["siglip"]["installed"] is False
    assert by_id["siglip"]["source"] == "missing"

    # 3. chat_settings.json model_paths alanını güvenle kaydedip geri okur
    settings_file = tmp_path / "chat_settings.json"
    saved = ChatSettings(model_paths={"bilge": str(bilge_dir), "gozcu": str(gozcu_cache)})
    save_chat_settings(saved, settings_file)
    reloaded = load_chat_settings(settings_file)
    assert reloaded.model_paths == {"bilge": str(bilge_dir), "gozcu": str(gozcu_cache)}


def test_embedder_and_vision_loader_respect_custom_model_paths(tmp_path: Path) -> None:
    bilge_dir = _make_fake_model_dir(tmp_path, "bilge_local", "config.json")
    siglip_dir = _make_fake_model_dir(tmp_path, "siglip_local", "config.json")
    gozcu_dir = _make_fake_model_dir(tmp_path, "gozcu_local", "model.safetensors")

    custom_paths = {
        "bilge": str(bilge_dir),
        "siglip": str(siglip_dir),
        "gozcu": str(gozcu_dir),
    }

    assert (
        resolve_effective_model_source("bilge", "BILGEM-AI/Bilge-embedding-1B", model_paths=custom_paths)
        == str(bilge_dir.resolve())
    )

    emb = BilgeEmbedder("BILGEM-AI/Bilge-embedding-1B", model_paths=custom_paths)
    assert emb.model_name_or_path == str(bilge_dir.resolve())

    vis = GozcuVisionEmbedder(
        "alpsei/gozcu-bilge-v2",
        vision_backbone="google/siglip-so400m-patch14-384",
        model_paths=custom_paths,
        _adapter_loader=lambda: (
            object(),
            {"proj_dim": 768, "vision_backbone": "google/siglip-so400m-patch14-384"},
        ),
    )
    assert vis.adapter_repo_or_path == str(gozcu_dir.resolve())
    assert vis.vision_backbone == str(siglip_dir.resolve())
    # Adaptör config.json içindeki varsayılan backbone, özel yerel siglip yolunu ezmemeli
    vis.load_adapter()
    assert vis.vision_backbone == str(siglip_dir.resolve())


def test_api_models_status_path_validation_and_sse_download(tmp_path: Path) -> None:
    cfg = tmp_path / "kasif.toml"
    db = tmp_path / "index.db"
    cfg.write_text(
        f'[model]\nname = "BILGEM-AI/Bilge-embedding-1B"\n[index]\nfolders = []\ndb = "{db.as_posix()}"\n',
        encoding="utf-8",
    )

    bilge_local = _make_fake_model_dir(tmp_path, "yerel_bilge", "config.json")
    empty_dir = tmp_path / "bos"
    empty_dir.mkdir()
    downloaded_cache: dict[str, str] = {}
    captured_embedder_names: list[str] = []

    def _fake_downloader(repo_id: str, *, on_progress=None) -> str:
        target = _make_fake_model_dir(
            tmp_path / "hf_cache",
            repo_id.replace("/", "__"),
            "model.safetensors",
        )
        if on_progress is not None:
            on_progress(
                {
                    "model": "gozcu",
                    "percent": 50,
                    "downloaded_mb": 17.5,
                    "total_mb": 35.0,
                    "status": "İndiriliyor…",
                }
            )
        downloaded_cache[repo_id] = str(target.resolve())
        return str(target.resolve())

    def _embedder_factory(name: str, device: str, dtype: str) -> FakeEmbedder:
        captured_embedder_names.append(name)
        return FakeEmbedder(dim=64)

    app = create_api_app(
        cfg,
        registry=ProviderRegistry(which_fn=lambda _: None),
        embedder_factory=_embedder_factory,
        model_cache_lookup=lambda repo: downloaded_cache.get(repo),
        model_downloader=_fake_downloader,
    )

    with TestClient(app) as client:
        # 1. Başlangıçta 3 model de eksik
        st0 = client.get("/api/models/status")
        assert st0.status_code == 200
        d0 = st0.json()
        assert d0["required_ready"] is False
        assert d0["missing_required"] == ["bilge"]
        assert len(d0["models"]) == 3

        # 2. Geçersiz klasör yolu 400 döner
        bad = client.post(
            "/api/models/path",
            json={"model": "bilge", "path": str(empty_dir)},
        )
        assert bad.status_code == 400

        # 3. Geçerli yerel bilge klasörü kaydedilir ve required_ready True olur
        ok = client.post(
            "/api/models/path",
            json={"model": "bilge", "path": str(bilge_local)},
        )
        assert ok.status_code == 200
        ok_data = ok.json()
        assert ok_data["saved"] is True
        assert ok_data["status"]["required_ready"] is True
        bilge_item = next(m for m in ok_data["status"]["models"] if m["id"] == "bilge")
        assert bilge_item["source"] == "custom"
        assert bilge_item["path"] == str(bilge_local.resolve())

        # Kayıtlı model_paths runtime.get_embedder tarafından kullanılır
        app.state.runtime.get_embedder("BILGEM-AI/Bilge-embedding-1B", "auto", "auto")
        assert captured_embedder_names[-1] == str(bilge_local.resolve())

        # 4. POST /api/models/download SSE ile canlı progress + model_done + done yayınlar
        dl = client.post("/api/models/download", json={"models": ["gozcu"]})
        assert dl.status_code == 200
        events = _parse_sse(dl.text)
        event_names = [name for name, _ in events]
        assert "progress" in event_names
        assert "model_done" in event_names
        assert "done" in event_names

        progress_percents = [p["percent"] for name, p in events if name == "progress"]
        assert 50 in progress_percents
        assert 100 in progress_percents

        done_payload = next(p for name, p in events if name == "done")
        gozcu_item = next(m for m in done_payload["models"] if m["id"] == "gozcu")
        assert gozcu_item["installed"] is True
        assert gozcu_item["source"] == "cache"

        # 5. Durum tekrar sorgulandığında bilge (custom) + gozcu (cache) kurulu görünür
        st1 = client.get("/api/models/status").json()
        assert st1["required_ready"] is True
        assert get_model_status("bilge", model_paths={"bilge": str(bilge_local)}).installed is True
