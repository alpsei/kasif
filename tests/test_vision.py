"""Gözcü-Bilge v2 görsel embedding, image_embeddings deposu, indeksleyici, FastAPI ve MCP testleri."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
import sqlite3
from types import SimpleNamespace
from typing import Any

from fastapi.testclient import TestClient
import numpy as np
from PIL import Image
import pytest

from kasif.api import create_api_app
from kasif.config import (
    ChunkConfig,
    IndexConfig,
    KasifConfig,
    SearchConfig,
    load_config,
)
from kasif.embed import FakeEmbedder
from kasif.indexer import (
    IMAGE_EXTENSIONS,
    search_images,
    sync_images,
    sync_targets,
)
from kasif.ocr import FakeImageOCR, RapidImageOCR
from kasif.providers.registry import ProviderRegistry
from kasif.server import KasifService, create_server
from kasif.store import IndexStore
from kasif.vision import (
    VISION_EMBEDDING_DIM,
    FakeVisionEmbedder,
    GozcuVisionEmbedder,
    create_dual_residual_mlp,
)


def _create_sample_image(
    path: Path, size: tuple[int, int] = (120, 80), color: tuple[int, int, int] = (40, 120, 200)
) -> Path:
    img = Image.new("RGB", size, color=color)
    img.save(path)
    return path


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


def test_dual_residual_mlp_shapes_and_local_safetensors_loading(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    from safetensors.torch import save_file

    adapter_dir = tmp_path / "gozcu_adapter"
    adapter_dir.mkdir()
    adapter = create_dual_residual_mlp(
        img_dim=16, txt_dim=32, proj_dim=8, num_blocks=1, dropout=0.4
    )
    adapter.eval()
    save_file(adapter.state_dict(), str(adapter_dir / "model.safetensors"))
    (adapter_dir / "config.json").write_text(
        json.dumps(
            {
                "version": "v2",
                "architecture": "DualResidualMLP",
                "vision_backbone": "google/siglip-so400m-patch14-384",
                "img_dim": 16,
                "txt_dim": 32,
                "proj_dim": 8,
                "num_blocks": 1,
                "dropout": 0.4,
            }
        ),
        encoding="utf-8",
    )

    vision = GozcuVisionEmbedder(adapter_dir, device="cpu", dtype="float32")
    assert vision.is_adapter_loaded is False
    assert vision.is_vision_loaded is False

    # Metin sorgusu yalnızca adaptörü ve mevcut metin embedder'ını kullanır (SigLIP yüklenmez).
    text_embedder = FakeEmbedder(dim=32)
    q_vecs = vision.encode_text_query(["sütun grafiği"], text_embedder)
    assert vision.is_adapter_loaded is True
    assert vision.is_vision_loaded is False
    assert vision.dim == 8
    assert q_vecs.shape == (1, 8)
    assert q_vecs.dtype == np.float32
    assert np.isclose(np.linalg.norm(q_vecs[0]), 1.0, atol=1e-5)

    # Doğrudan encode_image çıkışı da L2-normalize 8-dim olmalı
    with torch.no_grad():
        img_out = vision.load_adapter().encode_image(torch.randn(2, 16))
    assert tuple(img_out.shape) == (2, 8)


def test_gozcu_vision_embedder_lazy_loading_and_vram_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    img1 = _create_sample_image(tmp_path / "kedi.png", (100, 100), (200, 100, 50))
    img2 = _create_sample_image(tmp_path / "grafik.jpg", (160, 90), (50, 150, 200))

    events: list[str] = []

    class _FakeNoGrad:
        def __enter__(self) -> None:
            return None

        def __exit__(self, *_: object) -> None:
            return None

    class _FakeTensor:
        def __init__(self, arr: np.ndarray) -> None:
            self.arr = np.asarray(arr, dtype=np.float32)

        def to(self, device: Any = None, dtype: Any = None) -> _FakeTensor:
            return self

        def float(self) -> _FakeTensor:
            return self

        def detach(self) -> _FakeTensor:
            return self

        def cpu(self) -> _FakeTensor:
            return self

        def numpy(self) -> np.ndarray:
            return self.arr

    class _FakeCuda:
        def is_available(self) -> bool:
            return True

        def empty_cache(self) -> None:
            events.append("cuda_empty_cache")

    class _FakeTorch:
        bfloat16 = "bf16"
        float32 = "fp32"
        cuda = _FakeCuda()

        def no_grad(self) -> _FakeNoGrad:
            return _FakeNoGrad()

        def as_tensor(self, data: Any, dtype: Any = None, device: Any = None) -> _FakeTensor:
            return _FakeTensor(np.asarray(data, dtype=np.float32))

    class _FakeAdapter:
        def __init__(self) -> None:
            self.device_history: list[str] = []

        def to(self, device: str) -> _FakeAdapter:
            self.device_history.append(device)
            return self

        def encode_image(self, x: _FakeTensor) -> _FakeTensor:
            n = x.arr.shape[0]
            out = np.ones((n, VISION_EMBEDDING_DIM), dtype=np.float32)
            out[:, 0] = np.arange(1, n + 1, dtype=np.float32)
            return _FakeTensor(out)

        def encode_text(self, x: _FakeTensor) -> _FakeTensor:
            n = x.arr.shape[0]
            out = np.ones((n, VISION_EMBEDDING_DIM), dtype=np.float32)
            return _FakeTensor(out)

    class _FakeVisionModel:
        def __call__(self, *, pixel_values: _FakeTensor) -> Any:
            n = pixel_values.arr.shape[0]
            return SimpleNamespace(
                pooler_output=_FakeTensor(np.ones((n, 1152), dtype=np.float32))
            )

    class _FakeProcessor:
        def __call__(self, *, images: list[Any], return_tensors: str = "pt") -> dict[str, Any]:
            return {"pixel_values": _FakeTensor(np.zeros((len(images), 3, 4, 4), dtype=np.float32))}

    fake_adapter = _FakeAdapter()
    vision_loads = 0

    def _adapter_loader() -> tuple[Any, dict[str, Any]]:
        events.append("load_adapter")
        return fake_adapter, {"proj_dim": VISION_EMBEDDING_DIM}

    def _vision_loader(backbone: str, device: str, dtype: Any) -> tuple[Any, Any]:
        nonlocal vision_loads
        vision_loads += 1
        events.append(f"load_vision:{device}:{dtype}")
        return _FakeVisionModel(), _FakeProcessor()

    monkeypatch.setattr("kasif.vision.gc.collect", lambda: events.append("gc_collect"))

    embedder = GozcuVisionEmbedder(
        "alpsei/gozcu-bilge-v2",
        device="auto",
        dtype="auto",
        batch_size=1,
        _torch_module=_FakeTorch(),
        _adapter_loader=_adapter_loader,
        _vision_loader=_vision_loader,
    )

    assert events == []
    assert embedder.is_adapter_loaded is False
    assert embedder.is_vision_loaded is False

    # 1. Görsel indeksleme: SigLIP + adaptör yüklenir, iş bitince VRAM boşaltılır
    img_vecs = embedder.encode_images([img1, img2])
    assert img_vecs.shape == (2, VISION_EMBEDDING_DIM)
    assert img_vecs.dtype == np.float32
    assert vision_loads == 1
    assert embedder.is_vision_loaded is False
    assert "load_vision:cuda:bf16" in events
    assert "gc_collect" in events
    assert "cuda_empty_cache" in events
    assert fake_adapter.device_history[-1] == "cpu"

    # 2. Metinle görsel arama: SigLIP tekrar YÜKLENMEZ, mevcut metin embedder + metin projeksiyonu kullanılır
    text_embedder = FakeEmbedder(dim=64)
    txt_vecs = embedder.encode_text_query(["sevimli kedi"], text_embedder)
    assert txt_vecs.shape == (1, VISION_EMBEDDING_DIM)
    assert vision_loads == 1
    assert embedder.is_vision_loaded is False


def test_store_image_embeddings_table_and_incremental_sync(tmp_path: Path) -> None:
    db_path = tmp_path / "index.db"
    img_dir = tmp_path / "gorseller"
    img_dir.mkdir()
    (img_dir / ".git").mkdir()
    _create_sample_image(img_dir / ".git" / "ignored.png", (50, 50))

    cat_png = _create_sample_image(img_dir / "sevimli_kedi.png", (320, 240), (240, 180, 120))
    chart_jpg = _create_sample_image(img_dir / "sutun_grafigi.jpg", (640, 480), (40, 90, 180))
    photo_webp = _create_sample_image(img_dir / "doga_manzarasi.webp", (800, 600), (50, 160, 80))
    # Desteklenmeyen uzantı atlanmalı
    (img_dir / "notlar.md").write_text("# Not\n\nMetin dosyası.\n", encoding="utf-8")

    assert {".png", ".jpg", ".jpeg", ".webp"} == set(IMAGE_EXTENSIONS)

    text_embedder = FakeEmbedder(dim=128)
    vision_embedder = FakeVisionEmbedder(dim=VISION_EMBEDDING_DIM)
    fake_ocr = FakeImageOCR()

    with IndexStore(db_path) as store:
        # Metin ve görsel birlikte senkronize edilir; metin tabloları bozulmaz
        stats1 = sync_targets(
            [img_dir],
            store,
            text_embedder,
            vision_embedder=vision_embedder,
            ocr=fake_ocr,
        )
        assert stats1.added == 1  # sadece notlar.md
        assert stats1.images_indexed == 3
        assert stats1.images_unchanged == 0
        assert stats1.images_deleted == 0
        assert store.count_files() == 1
        assert store.count_image_embeddings() == 3
        assert len(vision_embedder.encode_images_calls) == 1

        # image_embeddings tablosu 768-dim float32 BLOB (768 * 4 = 3072 byte) saklar
        raw_conn = sqlite3.connect(db_path)
        row = raw_conn.execute(
            "SELECT path, mtime, size, embedding, width, height FROM image_embeddings WHERE path = ?",
            (str(cat_png.resolve()),),
        ).fetchone()
        raw_conn.close()
        assert row is not None
        assert len(row[3]) == VISION_EMBEDDING_DIM * 4
        assert row[4] == 320
        assert row[5] == 240

        # Değişiklik olmadan tekrar çalıştırma: tüm görseller atlanır, encode_images çağrılmaz!
        stats2 = sync_images([img_dir], store, vision_embedder, ocr=fake_ocr)
        assert stats2.indexed == 0
        assert stats2.unchanged == 3
        assert stats2.deleted == 0
        assert len(vision_embedder.encode_images_calls) == 1

        # Türkçe arama doğru görseli en üste getirir
        hits = search_images(
            "sütun grafiği",
            store,
            text_embedder,
            vision_embedder,
            k=3,
        )
        assert len(hits) == 3
        assert hits[0].path == str(chart_jpg.resolve())
        assert hits[0].width == 640
        assert hits[0].height == 480

        # Görsel silinince veritabanından temizlenir
        photo_webp.unlink()
        stats3 = sync_images([img_dir], store, vision_embedder, ocr=fake_ocr)
        assert stats3.deleted == 1
        assert stats3.unchanged == 2
        assert store.count_image_embeddings() == 2


def test_api_image_search_thumbnail_security_and_reindex_counts(tmp_path: Path) -> None:
    media_dir = tmp_path / "medya"
    media_dir.mkdir()
    doc_md = media_dir / "ozet.md"
    doc_md.write_text("# Özet\n\nMimari tasarım notları.\n", encoding="utf-8")
    cat_img = _create_sample_image(media_dir / "tekir_kedi.png", (400, 300), (200, 140, 80))
    chart_img = _create_sample_image(media_dir / "satis_grafigi.jpeg", (500, 350), (30, 100, 190))

    # İndekslenmemiş dış görsel (thumbnail uç noktası 403 vermeli!)
    secret_img = _create_sample_image(tmp_path / "gizli_dis_gorsel.png", (100, 100), (255, 0, 0))

    cfg = tmp_path / "kasif.toml"
    db = tmp_path / "index.db"
    cfg.write_text(
        f'[index]\nfolders = ["{media_dir.as_posix()}"]\ndb = "{db.as_posix()}"\n',
        encoding="utf-8",
    )

    registry = ProviderRegistry(which_fn=lambda _: None)
    fake_ocr = FakeImageOCR(
        {
            "satis_grafigi.jpeg": "Q4 Satış Raporu AUROC 0.94 AUPRC 0.89",
            "tekir_kedi.png": "",
        }
    )
    app = create_api_app(
        cfg,
        registry=registry,
        embedder=FakeEmbedder(dim=128),
        vision_embedder=FakeVisionEmbedder(dim=VISION_EMBEDDING_DIM),
        ocr=fake_ocr,
    )

    with TestClient(app) as client:
        # 1. Reindex SSE: hem metin hem görseller indekslenir, image_count döner
        reindex_resp = client.post("/api/reindex")
        assert reindex_resp.status_code == 200
        events = _parse_sse(reindex_resp.text)
        done = next(p for name, p in events if name == "done")
        assert done["file_count"] == 1
        assert done["image_count"] == 2
        assert done["stats"]["images_indexed"] == 2

        # 2. /api/sources image_count bilgisini döndürür
        sources = client.get("/api/sources").json()
        assert sources["file_count"] == 1
        assert sources["image_count"] == 2

        # 3. POST /api/search/images Türkçe sorgu ile sonuç döndürür
        search_resp = client.post(
            "/api/search/images",
            json={"query": "tekir kedi", "k": 5},
        )
        assert search_resp.status_code == 200
        payload = search_resp.json()
        assert payload["total_indexed"] == 2
        assert len(payload["results"]) == 2
        top = payload["results"][0]
        assert top["path"] == str(cat_img.resolve())
        assert top["filename"] == "tekir_kedi.png"
        assert top["width"] == 400
        assert top["height"] == 300
        assert 0.0 <= top["similarity_pct"] <= 100.0
        assert top["match_source"] == "görsel"
        assert top["ocr_snippet"] == ""

        # 3b. OCR teknik terim sorgusunda hibrit/metin eşleşmesi 1. sıraya çıkar
        ocr_resp = client.post(
            "/api/search/images",
            json={"query": "AUROC AUPRC", "k": 5},
        )
        assert ocr_resp.status_code == 200
        ocr_top = ocr_resp.json()["results"][0]
        assert ocr_top["filename"] == "satis_grafigi.jpeg"
        assert ocr_top["match_source"] in ("metin", "hibrit")
        assert "AUROC" in ocr_top["ocr_snippet"]

        # 4. GET /api/image-thumbnail indekslenmiş görsel için JPEG döndürür
        thumb_ok = client.get(
            "/api/image-thumbnail",
            params={"path": str(chart_img.resolve()), "size": 200},
        )
        assert thumb_ok.status_code == 200
        assert thumb_ok.headers["content-type"].startswith("image/jpeg")
        assert len(thumb_ok.content) > 100

        # 5. GET /api/image-thumbnail indekslenmemiş yol için 403 Forbidden döndürür!
        thumb_forbidden = client.get(
            "/api/image-thumbnail",
            params={"path": str(secret_img.resolve())},
        )
        assert thumb_forbidden.status_code == 403


def test_mcp_search_images_tool_and_config_vision_section(tmp_path: Path) -> None:
    docs_dir = tmp_path / "klasor"
    docs_dir.mkdir()
    chart_path = _create_sample_image(docs_dir / "pasta_grafigi.png", (300, 200))

    cfg_path = tmp_path / "kasif.toml"
    cfg_path.write_text(
        f'[index]\nfolders = ["{docs_dir.as_posix()}"]\ndb = "{(tmp_path / "index.db").as_posix()}"\n'
        '[vision]\nadapter = "alpsei/gozcu-bilge-v2"\nbatch_size = 4\n',
        encoding="utf-8",
    )
    cfg = load_config(cfg_path)
    assert cfg.vision.adapter == "alpsei/gozcu-bilge-v2"
    assert cfg.vision.batch_size == 4

    with IndexStore(cfg.index.db) as store:
        service = KasifService(
            config=cfg,
            store=store,
            embedder=FakeEmbedder(dim=128),
            vision_embedder=FakeVisionEmbedder(dim=VISION_EMBEDDING_DIM),
            ocr=FakeImageOCR({"pasta_grafigi.png": "Aylık Dağılım Grafiği"}),
            config_path=cfg_path,
        )
        summary = service.guncelle()
        assert "1 görsel indekslendi" in summary

        server = create_server(service)
        tools = asyncio.run(server.list_tools())
        assert "search_images" in {t.name for t in tools}

        result = asyncio.run(server.call_tool("search_images", {"sorgu": "pasta grafiği", "k": 3}))
        assert result.is_error is False
        text = result.content[0].text
        assert str(chart_path.resolve()) in text
        assert "300x200" in text


def test_rapid_image_ocr_lazy_loading_and_safe_fallback(tmp_path: Path) -> None:
    sample = _create_sample_image(tmp_path / "slayt_şğü.png", (120, 80))
    calls = 0

    def _fake_factory():
        nonlocal calls
        calls += 1

        def _engine(_img: Any):
            return (
                [
                    [[[0, 0], [10, 0], [10, 10], [0, 10]], "AUROC 0.94", 0.96],
                    [[[0, 0], [10, 0], [10, 10], [0, 10]], "gurultu", 0.20],
                    [[[0, 0], [10, 0], [10, 10], [0, 10]], "EXTI_PR", 0.91],
                ],
                [0.01],
            )

        return _engine

    ocr = RapidImageOCR(min_confidence=0.5, _engine_factory=_fake_factory)
    assert ocr.is_loaded is False

    # Olmayan dosya motoru bile yüklemeden "" döner
    assert ocr.extract_text(tmp_path / "yok.png") == ""
    assert ocr.is_loaded is False
    assert calls == 0

    # İlk gerçek görselde lazy-load olur, düşük güvenli gürültü filtrelenir
    extracted = ocr.extract_text(sample)
    assert ocr.is_loaded is True
    assert calls == 1
    assert extracted == "AUROC 0.94 EXTI_PR"


def test_legacy_db_migration_and_ocr_backfill_without_rerunning_siglip(tmp_path: Path) -> None:
    db_path = tmp_path / "legacy_index.db"
    img_dir = tmp_path / "arsiv"
    img_dir.mkdir()
    slide_path = _create_sample_image(img_dir / "eski_slayt.png", (300, 200))
    st = slide_path.stat()

    # Eski şemayı (ocr_text sütunu ve image_ocr_fts tablosu olmadan) manuel oluştur
    raw_conn = sqlite3.connect(db_path)
    raw_conn.execute(
        """
        CREATE TABLE image_embeddings (
            path TEXT PRIMARY KEY,
            mtime REAL NOT NULL,
            size INTEGER NOT NULL,
            embedding BLOB NOT NULL,
            width INTEGER NOT NULL,
            height INTEGER NOT NULL
        )
        """
    )
    vec = np.zeros(VISION_EMBEDDING_DIM, dtype=np.float32)
    vec[0] = 1.0
    raw_conn.execute(
        "INSERT INTO image_embeddings (path, mtime, size, embedding, width, height) VALUES (?, ?, ?, ?, ?, ?)",
        (str(slide_path.resolve()), float(st.st_mtime), int(st.st_size), vec.tobytes(), 300, 200),
    )
    raw_conn.commit()
    raw_conn.close()

    vision_embedder = FakeVisionEmbedder(dim=VISION_EMBEDDING_DIM)
    fake_ocr = FakeImageOCR({"eski_slayt.png": "OAuth2 Token Yenileme Akışı EXTI_PR"})

    # IndexStore açıldığında ALTER TABLE ile ocr_text eklenmeli, mevcut satır NULL kalmalı
    with IndexStore(db_path) as store:
        rec_before = store.get_image_embedding(str(slide_path.resolve()))
        assert rec_before is not None
        assert rec_before.ocr_text is None

        # sync_images çalıştırıldığında SigLIP (encode_images) ÇAĞRILMADAN yalnızca OCR backfill yapılır
        stats = sync_images([img_dir], store, vision_embedder, ocr=fake_ocr)
        assert stats.indexed == 0
        assert stats.ocr_updated == 1
        assert len(vision_embedder.encode_images_calls) == 0
        assert len(fake_ocr.calls) == 1

        rec_after = store.get_image_embedding(str(slide_path.resolve()))
        assert rec_after is not None
        assert rec_after.ocr_text == "OAuth2 Token Yenileme Akışı EXTI_PR"

        # Bir sonraki senkronizasyonda artık OCR da tekrar çalışmaz
        stats_again = sync_images([img_dir], store, vision_embedder, ocr=fake_ocr)
        assert stats_again.ocr_updated == 0
        assert stats_again.unchanged == 1
        assert len(fake_ocr.calls) == 1


def test_hybrid_search_promotes_exact_ocr_match_over_higher_visual_score(tmp_path: Path) -> None:
    db_path = tmp_path / "hybrid.db"

    # Sabit birim eksen vektörleriyle görsel skorları kesin olarak kontrol et
    q_vec = np.zeros(VISION_EMBEDDING_DIM, dtype=np.float32)
    q_vec[0] = 1.0

    # Fotoğraf A: yüksek görsel skor (0.55), OCR metni boş
    photo_vec = np.zeros(VISION_EMBEDDING_DIM, dtype=np.float32)
    photo_vec[0] = 0.55
    photo_vec[1] = float(np.sqrt(1.0 - 0.55**2))

    # Slayt B: düşük görsel skor (0.08), OCR'da birebir "AUROC AUPRC" geçiyor
    slide_vec = np.zeros(VISION_EMBEDDING_DIM, dtype=np.float32)
    slide_vec[0] = 0.08
    slide_vec[2] = float(np.sqrt(1.0 - 0.08**2))

    # Ekran görüntüsü C: düşük görsel skor (0.05), OCR'da EXTI_PR ve Türkçe büyük/küçük harfli metin var
    code_vec = np.zeros(VISION_EMBEDDING_DIM, dtype=np.float32)
    code_vec[0] = 0.05
    code_vec[3] = float(np.sqrt(1.0 - 0.05**2))

    # Hibrit Slayt D: hem orta görsel skor (0.35) hem OCR eşleşmesi
    hybrid_vec = np.zeros(VISION_EMBEDDING_DIM, dtype=np.float32)
    hybrid_vec[0] = 0.35
    hybrid_vec[4] = float(np.sqrt(1.0 - 0.35**2))

    with IndexStore(db_path) as store:
        store.upsert_image_embedding(
            path="/gorseller/normal_fotograf.jpg",
            mtime=1.0,
            size=1000,
            embedding=photo_vec,
            width=1200,
            height=800,
            ocr_text="",
        )
        store.upsert_image_embedding(
            path="/gorseller/metrik_slayti.png",
            mtime=1.0,
            size=1000,
            embedding=slide_vec,
            width=1920,
            height=1080,
            ocr_text="Sınıflandırma Değerlendirmesi: AUROC 0.94 ve AUPRC 0.89 sonuçları",
        )
        store.upsert_image_embedding(
            path="/gorseller/stm32_ekran.png",
            mtime=1.0,
            size=1000,
            embedding=code_vec,
            width=1440,
            height=900,
            ocr_text="STM32 EXTI_PR kesme bayrağı ve BAŞARI ORANI tablosu",
        )
        store.upsert_image_embedding(
            path="/gorseller/oauth_diyagrami.png",
            mtime=1.0,
            size=1000,
            embedding=hybrid_vec,
            width=1280,
            height=720,
            ocr_text="OAuth 2.0 Yetkilendirme Akışı ve Erişim Anahtarı",
        )

        # 1. Görsel skoru düşük (0.08) ama OCR'da "AUROC AUPRC" geçen slayt 1. sıraya çıkar
        res_metrics = store.search_images(q_vec, k=4, query_text="AUROC AUPRC")
        assert res_metrics[0].path == "/gorseller/metrik_slayti.png"
        assert res_metrics[0].match_source == "metin"
        assert "AUROC" in res_metrics[0].ocr_snippet
        assert res_metrics[0].score > res_metrics[1].score

        # 2. Özel karakter temizliği + teknik alt çizgili terim ("EXTI_PR?!") ve Türkçe katlama ("basari orani")
        res_exti = store.search_images(q_vec, k=4, query_text="exti_pr?! başarı oranı")
        assert res_exti[0].path == "/gorseller/stm32_ekran.png"
        assert res_exti[0].match_source == "metin"
        assert "EXTI_PR" in res_exti[0].ocr_snippet

        # 3. Hem görsel (>=0.20) hem OCR eşleşmesinde kaynak "hibrit" olur
        res_oauth = store.search_images(q_vec, k=4, query_text="OAuth yetkilendirme")
        assert res_oauth[0].path == "/gorseller/oauth_diyagrami.png"
        assert res_oauth[0].match_source == "hibrit"

        # 4. OCR eşleşmesi olmayan sorguda metinsiz normal fotoğraf görsel skoruyla 1. sırada kalır
        res_visual = store.search_images(q_vec, k=4, query_text="gün batımı deniz")
        assert res_visual[0].path == "/gorseller/normal_fotograf.jpg"
        assert res_visual[0].match_source == "görsel"
        assert res_visual[0].ocr_snippet == ""

        # 5. Görsel silindiğinde FTS5 tablosundan da temizlenir
        assert store.delete_image_embedding("/gorseller/metrik_slayti.png") is True
        res_after_delete = store.search_images(q_vec, k=4, query_text="AUROC AUPRC")
        assert all(item.path != "/gorseller/metrik_slayti.png" for item in res_after_delete)

