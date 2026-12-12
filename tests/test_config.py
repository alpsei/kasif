"""kasif.toml yapılandırma testleri."""

from pathlib import Path

import pytest

from kasif.config import DEFAULT_MODEL_NAME, load_config


def test_load_config_returns_defaults_when_file_missing(tmp_path: Path) -> None:
    cfg = load_config(tmp_path / "olmayan.toml")

    assert cfg.model.name == DEFAULT_MODEL_NAME
    assert cfg.model.device == "auto"
    assert cfg.model.dtype == "auto"
    assert cfg.chunk.min_words == 200
    assert cfg.chunk.max_words == 400
    assert cfg.chunk.overlap_words == 40
    assert cfg.search.default_k == 5
    assert cfg.search.max_snippet_chars == 400


def test_load_config_reads_custom_toml_and_resolves_relative_paths(tmp_path: Path) -> None:
    config_file = tmp_path / "kasif.toml"
    config_file.write_text(
        """
[model]
name = "yerel/bilge-model"
device = "cpu"
dtype = "float32"

[index]
folders = ["belgeler", "notlar"]
db = "veri/kasif.db"

[chunk]
min_words = 150
max_words = 300
overlap_words = 30

[search]
default_k = 3
max_snippet_chars = 250
""",
        encoding="utf-8",
    )

    cfg = load_config(config_file)

    assert cfg.model.name == "yerel/bilge-model"
    assert cfg.model.device == "cpu"
    assert cfg.model.dtype == "float32"
    assert cfg.index.folders == (
        (tmp_path / "belgeler").resolve(),
        (tmp_path / "notlar").resolve(),
    )
    assert cfg.index.db == (tmp_path / "veri" / "kasif.db").resolve()
    assert cfg.chunk.min_words == 150
    assert cfg.chunk.max_words == 300
    assert cfg.chunk.overlap_words == 30
    assert cfg.search.default_k == 3
    assert cfg.search.max_snippet_chars == 250


def test_load_config_validates_invalid_values(tmp_path: Path) -> None:
    bad_device = tmp_path / "bad_device.toml"
    bad_device.write_text('[model]\ndevice = "tpu"\n', encoding="utf-8")
    with pytest.raises(ValueError):
        load_config(bad_device)

    bad_k = tmp_path / "bad_k.toml"
    bad_k.write_text("[search]\ndefault_k = 0\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_config(bad_k)

    bad_chunk = tmp_path / "bad_chunk.toml"
    bad_chunk.write_text("[chunk]\nmin_words = 300\nmax_words = 200\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_config(bad_chunk)
