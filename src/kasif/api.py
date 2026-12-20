"""Kâşif yerel REST + SSE arka ucu (Tauri v2 masaüstü arayüzü için, 127.0.0.1)."""

from __future__ import annotations

import argparse
import asyncio
from contextlib import asynccontextmanager
from dataclasses import asdict
import io
import json
import os
from pathlib import Path
import queue
import subprocess
import sys
import threading
from typing import Any, AsyncIterator, Callable
from urllib.parse import unquote, urlparse

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response, StreamingResponse
from pydantic import BaseModel, Field

from kasif import __version__
from kasif.chat_store import (
    DEFAULT_RAG_MIN_SCORE,
    DEFAULT_RAG_TOP_K,
    ChatSessionRecord,
    ChatSettings,
    ChatStore,
    StoredChatMessage,
    load_chat_settings,
    make_session_title,
    save_chat_settings,
)
from kasif.config import (
    ensure_config_file,
    load_config,
    yol_cikar,
    yol_ekle,
)
from kasif.embed import BilgeEmbedder, Embedder, FakeEmbedder
from kasif.gui import format_stats_summary
from kasif.indexer import (
    IndexStats,
    ara as search_index,
    search_images as search_image_index,
    sync_targets,
)
from kasif.models_manager import (
    download_model,
    get_all_models_status,
    get_model_spec,
    normalize_model_ids,
    resolve_effective_model_source,
    validate_local_model_dir,
)
from kasif.ocr import ImageOCR
from kasif.vision import GozcuVisionEmbedder, VisionEmbedder
from kasif.providers.base import (
    STRICT_RAG_NOT_FOUND_MESSAGE,
    ChatMessage,
    MessageTokenMetrics,
    ProviderRequest,
    SourceReference,
    TokenUsage,
    filter_conversation_history,
    select_rag_sources,
)
from kasif.providers.openai_compat import fetch_openai_models
from kasif.providers.registry import ProviderRegistry
from kasif.providers.tokens import LocalTokenCounter, compute_payload_token_metrics
from kasif.store import IndexStore


def _sse_event(event: str, payload: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"


def _resolve_local_file_uri(raw: str) -> Path:
    text = raw.strip()
    if text.lower().startswith("file://"):
        parsed = urlparse(text)
        decoded = unquote(parsed.path)
        if parsed.netloc and parsed.netloc.lower() != "localhost":
            decoded = f"//{parsed.netloc}{decoded}"
        # Windows file:///C:/... biçiminde baştaki eğik çizgiyi kaldır
        if sys.platform == "win32" and len(decoded) >= 3 and decoded[0] == "/" and decoded[2] == ":":
            decoded = decoded[1:]
        return Path(decoded)
    return Path(text).expanduser()


def open_local_file_path(raw: str) -> Path:
    """Yerel dosyayı veya file:/// URI'sini işletim sisteminin varsayılan uygulamasıyla açar."""
    target = _resolve_local_file_uri(raw)
    if not target.exists():
        raise FileNotFoundError(f"Dosya bulunamadı: {target}")
    if sys.platform == "win32" and hasattr(os, "startfile"):
        os.startfile(str(target))
    elif sys.platform == "darwin":
        subprocess.Popen(["open", str(target)])
    else:
        subprocess.Popen(["xdg-open", str(target)])
    return target


def _serialize_session(session: ChatSessionRecord) -> dict[str, Any]:
    return {
        "id": session.id,
        "title": session.title,
        "provider_id": session.provider_id,
        "model": session.model,
        "created_at": session.created_at,
        "updated_at": session.updated_at,
    }


def _serialize_message(msg: StoredChatMessage) -> dict[str, Any]:
    return {
        "id": msg.id,
        "session_id": msg.session_id,
        "role": msg.role,
        "content": msg.content,
        "sources": [
            {
                **src.to_dict(),
                "filename": src.filename,
                "location_label": src.location_label,
            }
            for src in msg.sources
        ],
        "usage": msg.usage.to_dict() if msg.usage is not None else None,
        "usage_display": msg.usage.format_display() if msg.usage is not None else "",
        "created_at": msg.created_at,
    }


def _serialize_source_ref(src: SourceReference) -> dict[str, Any]:
    return {
        **src.to_dict(),
        "filename": src.filename,
        "location_label": src.location_label,
    }


class SourcePathBody(BaseModel):
    path: str


class SettingsUpdateBody(BaseModel):
    active_provider: str | None = None
    cli_models: dict[str, str] | None = None
    openai_base_url: str | None = None
    openai_model: str | None = None
    openai_api_key: str | None = None
    rag_top_k: int | None = Field(default=None, ge=1, le=20)
    rag_dynamic: bool | None = None
    rag_min_score: float | None = Field(default=None, ge=0.10, le=0.95)
    rag_for_cli: bool | None = None
    strict_rag: bool | None = None
    compare_bilge_tokens: bool | None = None
    local_thinking_enabled: bool | None = None


class TestModelsBody(BaseModel):
    base_url: str
    api_key: str = ""


class CreateChatBody(BaseModel):
    title: str = "Yeni sohbet"
    provider_id: str | None = None
    model: str | None = None


class SendMessageBody(BaseModel):
    content: str
    provider_id: str | None = None
    model: str | None = None
    use_rag: bool | None = None
    compare_bilge: bool | None = None


class OpenFileBody(BaseModel):
    path: str


class ImageSearchBody(BaseModel):
    query: str
    k: int = Field(default=12, ge=1, le=100)


class ModelPathBody(BaseModel):
    model: str
    path: str = ""


class ModelDownloadBody(BaseModel):
    model: str | None = None
    models: list[str] | None = None


def _render_thumbnail_jpeg(path: Path, max_size: int) -> bytes:
    """Yerel görselden EXIF uyumlu küçük JPEG önizleme üretir."""
    from PIL import Image, ImageOps

    with Image.open(path) as raw_img:
        img = ImageOps.exif_transpose(raw_img)
        if img.mode in ("RGBA", "LA", "P"):
            rgba = img.convert("RGBA")
            bg = Image.new("RGB", rgba.size, (255, 255, 255))
            bg.paste(rgba, mask=rgba.split()[-1])
            img = bg
        elif img.mode != "RGB":
            img = img.convert("RGB")

        img.thumbnail((max_size, max_size), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=82, optimize=True)
        return buf.getvalue()


class KasifApiRuntime:
    """FastAPI uç noktalarının paylaştığı thread-safe çalışma zamanı durumu."""

    def __init__(
        self,
        config_path: Path,
        *,
        chat_store: ChatStore | None = None,
        registry: ProviderRegistry | None = None,
        embedder: Embedder | None = None,
        embedder_factory: Callable[[str, str, str], Embedder] | None = None,
        vision_embedder: VisionEmbedder | None = None,
        vision_embedder_factory: Callable[[str, str, str, str, int], VisionEmbedder]
        | None = None,
        ocr: ImageOCR | None = None,
        model_cache_lookup: Callable[[str], str | None] | None = None,
        model_downloader: Callable[..., str] | None = None,
    ) -> None:
        self.config_path = ensure_config_file(config_path).resolve()
        config = load_config(self.config_path)
        db_dir = (
            config.index.db.parent
            if str(config.index.db) != ":memory:"
            else self.config_path.parent
        )
        self.settings_path = db_dir / "chat_settings.json"
        self.settings: ChatSettings = load_chat_settings(self.settings_path)
        self.chat_store = chat_store or ChatStore(db_dir / "chat.db")
        self._owns_chat_store = chat_store is None
        self.registry = registry or ProviderRegistry(
            openai_config=self.settings.openai_config()
        )
        self.token_counter = LocalTokenCounter()

        self._lock = threading.RLock()
        self._reindex_lock = threading.Lock()
        self._download_lock = threading.Lock()
        self._embedder: Embedder | None = embedder
        self._embedder_key: tuple[str, str, str] | None = (
            ("injected", "", "") if embedder is not None else None
        )
        self._embedder_factory = embedder_factory or (
            lambda name, device, dtype: BilgeEmbedder(name, device=device, dtype=dtype)
        )
        self._vision_embedder: VisionEmbedder | None = vision_embedder
        self._vision_embedder_key: tuple[str, str, str, str, int] | None = (
            ("injected", "", "", "", 0) if vision_embedder is not None else None
        )
        self._vision_embedder_factory = vision_embedder_factory or (
            lambda adapter, backbone, device, dtype, batch_size: GozcuVisionEmbedder(
                adapter,
                vision_backbone=backbone,
                device=device,
                dtype=dtype,
                batch_size=batch_size,
            )
        )
        self.ocr: ImageOCR | None = ocr
        self._model_cache_lookup = model_cache_lookup
        self._model_downloader = model_downloader
        self._active_cancels: dict[int, threading.Event] = {}

    def close(self) -> None:
        with self._lock:
            for ev in self._active_cancels.values():
                ev.set()
            self._active_cancels.clear()
        if self._owns_chat_store:
            self.chat_store.close()

    def get_embedder(self, model_name: str, device: str, dtype: str) -> Embedder:
        effective_name = resolve_effective_model_source(
            "bilge", model_name, model_paths=self.settings.model_paths
        )
        key = (effective_name, device, dtype)
        with self._lock:
            if self._embedder is not None and (
                self._embedder_key == ("injected", "", "") or self._embedder_key == key
            ):
                return self._embedder
            self._embedder = self._embedder_factory(effective_name, device, dtype)
            self._embedder_key = key
            return self._embedder

    def get_vision_embedder(
        self,
        adapter: str,
        backbone: str,
        device: str,
        dtype: str,
        batch_size: int,
    ) -> VisionEmbedder:
        effective_adapter = resolve_effective_model_source(
            "gozcu", adapter, model_paths=self.settings.model_paths
        )
        effective_backbone = resolve_effective_model_source(
            "siglip", backbone, model_paths=self.settings.model_paths
        )
        key = (effective_adapter, effective_backbone, device, dtype, batch_size)
        with self._lock:
            if self._vision_embedder is not None and (
                self._vision_embedder_key == ("injected", "", "", "", 0)
                or self._vision_embedder_key == key
            ):
                return self._vision_embedder
            self._vision_embedder = self._vision_embedder_factory(
                effective_adapter, effective_backbone, device, dtype, batch_size
            )
            self._vision_embedder_key = key
            return self._vision_embedder

    def invalidate_model_cache(self, model_id: str) -> None:
        with self._lock:
            if model_id == "bilge" and self._embedder_key != ("injected", "", ""):
                self._embedder = None
                self._embedder_key = None
            elif model_id in ("siglip", "gozcu") and self._vision_embedder_key != (
                "injected",
                "",
                "",
                "",
                0,
            ):
                self._vision_embedder = None
                self._vision_embedder_key = None

    def get_models_status_payload(self) -> dict[str, Any]:
        config = load_config(self.config_path)
        return get_all_models_status(
            model_paths=self.settings.model_paths,
            config=config,
            cache_lookup=self._model_cache_lookup,
        )

    def sync_tokenizer(self) -> None:
        with self._lock:
            emb = self._embedder
        model_obj = getattr(emb, "_model", None)
        tok = getattr(model_obj, "tokenizer", None)
        if tok is not None:
            self.token_counter.attach_tokenizer(tok)

    def register_cancel(self, session_id: int) -> threading.Event:
        ev = threading.Event()
        with self._lock:
            prev = self._active_cancels.get(session_id)
            if prev is not None:
                prev.set()
            self._active_cancels[session_id] = ev
        return ev

    def cancel_session(self, session_id: int) -> bool:
        with self._lock:
            ev = self._active_cancels.get(session_id)
            if ev is not None:
                ev.set()
                return True
        return False

    def clear_cancel(self, session_id: int, ev: threading.Event) -> None:
        with self._lock:
            if self._active_cancels.get(session_id) is ev:
                del self._active_cancels[session_id]

    def get_sources_payload(self) -> dict[str, Any]:
        config = load_config(self.config_path)
        items: list[dict[str, Any]] = []
        for path in config.index.folders:
            exists = path.exists()
            kind = "missing" if not exists else ("dir" if path.is_dir() else "file")
            items.append(
                {
                    "path": str(path),
                    "name": path.name or str(path),
                    "kind": kind,
                    "exists": exists,
                }
            )
        file_count, chunk_count, image_count = 0, 0, 0
        try:
            with IndexStore(config.index.db) as store:
                file_count = store.count_files()
                chunk_count = store.count_chunks()
                image_count = store.count_image_embeddings()
        except Exception:
            pass
        return {
            "folders": items,
            "file_count": file_count,
            "chunk_count": chunk_count,
            "image_count": image_count,
            "config_path": str(self.config_path),
            "db_path": str(config.index.db),
        }

    def retrieve_sources(self, query: str) -> list[SourceReference]:
        if not query.strip():
            return []
        config = load_config(self.config_path)
        with IndexStore(config.index.db) as store:
            if store.count_chunks() == 0:
                return []
            embedder = self.get_embedder(
                config.model.name, config.model.device, config.model.dtype
            )
            hits = search_index(
                query,
                store,
                embedder,
                tur="hepsi",
                k=max(1, self.settings.rag_top_k),
            )
        self.sync_tokenizer()
        candidates = [
            SourceReference(
                path=item.path,
                start_line=item.start_line,
                end_line=item.end_line,
                tur=item.tur,
                score=item.score,
                snippet=item.text,
            )
            for item in hits
        ]
        return select_rag_sources(
            candidates,
            dynamic=self.settings.rag_dynamic,
            min_score=self.settings.rag_min_score,
        )

    def compute_metrics(
        self,
        *,
        question: str,
        sources: list[SourceReference],
        answer: str,
        compare_enabled: bool,
        zero_with_bilge: bool = False,
    ) -> MessageTokenMetrics:
        config = load_config(self.config_path)
        self.sync_tokenizer()
        tokenizer = self.token_counter.resolve_tokenizer(config.model.name)

        corpus_tokens: int | None = None
        if compare_enabled:
            try:
                with IndexStore(config.index.db) as store:
                    chunk_count = store.count_chunks()
                    if str(config.index.db) == ":memory:":
                        corpus_tokens = sum(
                            self.token_counter.count(
                                t, model_name_or_path=config.model.name
                            )
                            for t in store.get_all_chunk_texts()
                        )
                    else:
                        corpus_tokens = self.token_counter.count_corpus_tokens(
                            db_path=config.index.db,
                            chunk_count=chunk_count,
                            chunk_texts_loader=store.get_all_chunk_texts,
                            model_name_or_path=config.model.name,
                        )
            except Exception:
                corpus_tokens = 0

        metrics = compute_payload_token_metrics(
            question=question,
            selected_sources=sources,
            answer=answer,
            compare_enabled=compare_enabled,
            corpus_tokens=corpus_tokens,
            tokenizer=tokenizer,
        )
        if zero_with_bilge:
            return MessageTokenMetrics(
                with_bilge=TokenUsage(input_tokens=0, output_tokens=0, total_tokens=0),
                without_bilge=metrics.without_bilge,
                compare_enabled=compare_enabled,
            )
        return metrics


def create_api_app(
    config_path: str | Path = "kasif.toml",
    *,
    chat_store: ChatStore | None = None,
    registry: ProviderRegistry | None = None,
    embedder: Embedder | None = None,
    embedder_factory: Callable[[str, str, str], Embedder] | None = None,
    vision_embedder: VisionEmbedder | None = None,
    vision_embedder_factory: Callable[[str, str, str, str, int], VisionEmbedder]
    | None = None,
    ocr: ImageOCR | None = None,
    model_cache_lookup: Callable[[str], str | None] | None = None,
    model_downloader: Callable[..., str] | None = None,
) -> FastAPI:
    """Kâşif yerel REST + SSE FastAPI uygulamasını oluşturur."""
    runtime = KasifApiRuntime(
        Path(config_path),
        chat_store=chat_store,
        registry=registry,
        embedder=embedder,
        embedder_factory=embedder_factory,
        vision_embedder=vision_embedder,
        vision_embedder_factory=vision_embedder_factory,
        ocr=ocr,
        model_cache_lookup=model_cache_lookup,
        model_downloader=model_downloader,
    )

    @asynccontextmanager
    async def _lifespan(_app: FastAPI):
        try:
            yield
        finally:
            runtime.close()

    app = FastAPI(title="Kâşif Yerel API", version=__version__, lifespan=_lifespan)
    app.state.runtime = runtime

    app.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://tauri.localhost",
            "https://tauri.localhost",
            "tauri://localhost",
            "http://localhost:1420",
            "http://127.0.0.1:1420",
            "http://localhost:5173",
            "http://127.0.0.1:5173",
        ],
        allow_origin_regex=r"^https?://(localhost|127\.0\.0\.1)(:\d+)?$",
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/api/health")
    def get_health() -> dict[str, Any]:
        cfg = load_config(runtime.config_path)
        return {
            "status": "ok",
            "version": __version__,
            "config_path": str(runtime.config_path),
            "db_path": str(cfg.index.db),
        }

    @app.get("/api/models/status")
    def get_models_status() -> dict[str, Any]:
        return runtime.get_models_status_payload()

    @app.post("/api/models/path")
    def set_model_path(body: ModelPathBody) -> dict[str, Any]:
        model_id = body.model.strip().lower()
        try:
            get_model_spec(model_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        cleaned_path = body.path.strip()
        if not cleaned_path:
            runtime.settings.model_paths.pop(model_id, None)
            save_chat_settings(runtime.settings, runtime.settings_path)
            runtime.invalidate_model_cache(model_id)
            return {
                "saved": True,
                "model": model_id,
                "path": "",
                "status": runtime.get_models_status_payload(),
            }

        try:
            validated = validate_local_model_dir(model_id, cleaned_path)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        runtime.settings.model_paths[model_id] = str(validated)
        save_chat_settings(runtime.settings, runtime.settings_path)
        runtime.invalidate_model_cache(model_id)
        return {
            "saved": True,
            "model": model_id,
            "path": str(validated),
            "status": runtime.get_models_status_payload(),
        }

    @app.post("/api/models/download")
    async def api_download_models(
        body: ModelDownloadBody, request: Request
    ) -> StreamingResponse:
        requested: list[str] = []
        if body.models:
            requested.extend(body.models)
        if body.model:
            requested.append(body.model)
        try:
            model_ids = normalize_model_ids(requested)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        if not runtime._download_lock.acquire(blocking=False):
            raise HTTPException(
                status_code=409, detail="Model indirme işlemi zaten devam ediyor."
            )

        q: queue.Queue[str | None] = queue.Queue()

        def _worker() -> None:
            try:
                for mid in model_ids:
                    def _on_progress(payload: dict[str, Any]) -> None:
                        q.put(_sse_event("progress", payload))

                    local_path = download_model(
                        mid,
                        on_progress=_on_progress,
                        downloader=runtime._model_downloader,
                    )
                    runtime.invalidate_model_cache(mid)
                    q.put(
                        _sse_event(
                            "model_done",
                            {"model": mid, "path": local_path},
                        )
                    )

                q.put(_sse_event("done", runtime.get_models_status_payload()))
            except Exception as exc:
                q.put(
                    _sse_event(
                        "error",
                        {
                            "model": model_ids[0] if len(model_ids) == 1 else "",
                            "detail": str(exc),
                        },
                    )
                )
            finally:
                runtime._download_lock.release()
                q.put(None)

        threading.Thread(target=_worker, daemon=True).start()

        async def _stream() -> AsyncIterator[str]:
            while True:
                try:
                    item = await asyncio.to_thread(q.get, True, 0.25)
                except queue.Empty:
                    if await request.is_disconnected():
                        break
                    continue
                if item is None:
                    break
                yield item

        return StreamingResponse(_stream(), media_type="text/event-stream")

    @app.get("/api/providers")
    def get_providers() -> dict[str, Any]:
        infos = runtime.registry.list_infos()
        active = runtime.settings.active_provider
        if not any(i.id == active and i.available for i in infos):
            active = runtime.registry.first_available_id()
        return {
            "active_provider": active,
            "providers": [
                {
                    "id": info.id,
                    "label": info.label,
                    "kind": info.kind,
                    "available": info.available,
                    "unavailable_reason": info.unavailable_reason,
                    "default_model": info.default_model,
                    "models": list(info.models),
                    "executable": info.executable,
                }
                for info in infos
            ],
        }

    @app.get("/api/settings")
    def get_settings() -> dict[str, Any]:
        return asdict(runtime.settings)

    @app.put("/api/settings")
    def put_settings(body: SettingsUpdateBody) -> dict[str, Any]:
        s = runtime.settings
        if body.active_provider is not None:
            s.active_provider = body.active_provider
        if body.cli_models is not None:
            s.cli_models = {str(k): str(v) for k, v in body.cli_models.items()}
        if body.openai_base_url is not None:
            s.openai_base_url = body.openai_base_url.strip() or "http://localhost:11434/v1"
        if body.openai_model is not None:
            s.openai_model = body.openai_model.strip() or "llama3.2"
        if body.openai_api_key is not None:
            s.openai_api_key = body.openai_api_key.strip()
        if body.rag_top_k is not None:
            s.rag_top_k = max(1, min(20, int(body.rag_top_k)))
        if body.rag_dynamic is not None:
            s.rag_dynamic = bool(body.rag_dynamic)
        if body.rag_min_score is not None:
            s.rag_min_score = round(max(0.10, min(0.95, float(body.rag_min_score))), 2)
        if body.rag_for_cli is not None:
            s.rag_for_cli = bool(body.rag_for_cli)
        if body.strict_rag is not None:
            s.strict_rag = bool(body.strict_rag)
        if body.compare_bilge_tokens is not None:
            s.compare_bilge_tokens = bool(body.compare_bilge_tokens)
        if body.local_thinking_enabled is not None:
            s.local_thinking_enabled = bool(body.local_thinking_enabled)

        save_chat_settings(s, runtime.settings_path)
        runtime.registry.update_openai_config(s.openai_config())
        return asdict(s)

    @app.post("/api/settings/test-models")
    async def test_models(body: TestModelsBody) -> dict[str, Any]:
        try:
            models = await asyncio.to_thread(
                fetch_openai_models, body.base_url, body.api_key
            )
            return {"ok": True, "models": models}
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/sources")
    def get_sources() -> dict[str, Any]:
        return runtime.get_sources_payload()

    @app.post("/api/sources")
    def add_source(body: SourcePathBody) -> dict[str, Any]:
        try:
            added, _ = yol_ekle(body.path, runtime.config_path)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        payload = runtime.get_sources_payload()
        payload["added"] = added
        return payload

    @app.delete("/api/sources")
    async def delete_source(
        request: Request,
        path: str | None = Query(default=None),
    ) -> dict[str, Any]:
        target_path = path
        if not target_path:
            try:
                raw_body = await request.json()
                if isinstance(raw_body, dict) and raw_body.get("path"):
                    target_path = str(raw_body["path"])
            except Exception:
                pass
        if not target_path:
            raise HTTPException(status_code=400, detail="Kaldırılacak yol belirtilmedi.")
        removed, _ = yol_cikar(target_path, runtime.config_path)
        payload = runtime.get_sources_payload()
        payload["removed"] = removed
        return payload

    @app.post("/api/reindex")
    async def reindex_sources(request: Request) -> StreamingResponse:
        if not runtime._reindex_lock.acquire(blocking=False):
            raise HTTPException(
                status_code=409, detail="İndeksleme zaten devam ediyor."
            )

        q: queue.Queue[str | None] = queue.Queue()

        def _worker() -> None:
            try:
                config = load_config(runtime.config_path)
                q.put(_sse_event("status", {"text": "Embedding modeli hazırlanıyor…"}))
                embedder = runtime.get_embedder(
                    config.model.name, config.model.device, config.model.dtype
                )
                vision_embedder: VisionEmbedder | None = None
                if runtime._vision_embedder_key == ("injected", "", "", "", 0) or (
                    not isinstance(embedder, FakeEmbedder)
                    and runtime.get_models_status_payload().get("vision_ready", False)
                ):
                    vision_embedder = runtime.get_vision_embedder(
                        config.vision.adapter,
                        config.vision.vision_backbone,
                        config.vision.device,
                        config.vision.dtype,
                        config.vision.batch_size,
                    )
                q.put(_sse_event("status", {"text": "Dosyalar ve görseller taranıyor…"}))

                def _on_progress(current: int, total: int, filename: str) -> None:
                    q.put(
                        _sse_event(
                            "progress",
                            {"current": current, "total": total, "filename": filename},
                        )
                    )

                with IndexStore(config.index.db) as store:
                    stats: IndexStats = sync_targets(
                        config.index.folders,
                        store,
                        embedder,
                        min_words=config.chunk.min_words,
                        max_words=config.chunk.max_words,
                        overlap_words=config.chunk.overlap_words,
                        progress_callback=_on_progress,
                        vision_embedder=vision_embedder,
                        ocr=runtime.ocr,
                    )
                    file_count = store.count_files()
                    chunk_count = store.count_chunks()
                    image_count = store.count_image_embeddings()

                runtime.sync_tokenizer()
                q.put(
                    _sse_event(
                        "done",
                        {
                            "summary": format_stats_summary(stats),
                            "stats": {
                                "added": stats.added,
                                "updated": stats.updated,
                                "unchanged": stats.unchanged,
                                "deleted": stats.deleted,
                                "chunks_indexed": stats.chunks_indexed,
                                "images_extracted": stats.images_extracted,
                                "images_indexed": stats.images_indexed,
                                "images_unchanged": stats.images_unchanged,
                                "images_deleted": stats.images_deleted,
                                "images_ocr_updated": stats.images_ocr_updated,
                                "skipped": stats.skipped,
                                "warnings": list(stats.warnings),
                            },
                            "file_count": file_count,
                            "chunk_count": chunk_count,
                            "image_count": image_count,
                        },
                    )
                )
            except Exception as exc:
                q.put(_sse_event("error", {"detail": str(exc)}))
            finally:
                runtime._reindex_lock.release()
                q.put(None)

        threading.Thread(target=_worker, daemon=True).start()

        async def _stream() -> AsyncIterator[str]:
            while True:
                try:
                    item = await asyncio.to_thread(q.get, True, 0.25)
                except queue.Empty:
                    if await request.is_disconnected():
                        break
                    continue
                if item is None:
                    break
                yield item

        return StreamingResponse(_stream(), media_type="text/event-stream")

    @app.get("/api/chats")
    def list_chats() -> dict[str, Any]:
        sessions = runtime.chat_store.list_sessions()
        return {"chats": [_serialize_session(s) for s in sessions]}

    @app.post("/api/chats")
    def create_chat(body: CreateChatBody | None = None) -> dict[str, Any]:
        req = body or CreateChatBody()
        provider_id = req.provider_id or runtime.settings.active_provider
        model = (
            req.model
            if req.model is not None
            else runtime.settings.model_for_provider(provider_id)
        )
        session = runtime.chat_store.create_session(
            title=req.title or "Yeni sohbet",
            provider_id=provider_id,
            model=model,
        )
        return _serialize_session(session)

    @app.get("/api/chats/{chat_id}")
    def get_chat(chat_id: int) -> dict[str, Any]:
        session = runtime.chat_store.get_session(chat_id)
        if session is None:
            raise HTTPException(status_code=404, detail="Sohbet bulunamadı.")
        messages = runtime.chat_store.get_messages(chat_id)
        return {
            "chat": _serialize_session(session),
            "messages": [_serialize_message(m) for m in messages],
        }

    @app.delete("/api/chats/{chat_id}")
    def delete_chat(chat_id: int) -> dict[str, Any]:
        runtime.cancel_session(chat_id)
        deleted = runtime.chat_store.delete_session(chat_id)
        if not deleted:
            raise HTTPException(status_code=404, detail="Sohbet bulunamadı.")
        return {"deleted": True, "id": chat_id}

    @app.post("/api/chats/{chat_id}/stop")
    def stop_chat_stream(chat_id: int) -> dict[str, Any]:
        stopped = runtime.cancel_session(chat_id)
        return {"stopped": stopped, "chat_id": chat_id}

    @app.post("/api/chats/{chat_id}/messages")
    async def send_chat_message(
        chat_id: int,
        body: SendMessageBody,
        request: Request,
    ) -> StreamingResponse:
        session = runtime.chat_store.get_session(chat_id)
        if session is None:
            raise HTTPException(status_code=404, detail="Sohbet bulunamadı.")

        user_text = body.content.strip()
        if not user_text:
            raise HTTPException(status_code=400, detail="Mesaj metni boş olamaz.")

        provider_id = body.provider_id or runtime.settings.active_provider
        try:
            provider = runtime.registry.get(provider_id)
        except KeyError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        info = provider.info()
        if not info.available:
            raise HTTPException(
                status_code=400,
                detail=info.unavailable_reason
                or f"{info.label} bu sistemde kurulu değil.",
            )

        model_name = (
            body.model
            if body.model is not None
            else runtime.settings.model_for_provider(provider_id)
        )
        use_rag = (
            True
            if info.kind == "api"
            else (
                body.use_rag
                if body.use_rag is not None
                else runtime.settings.rag_for_cli
            )
        )
        compare_bilge = (
            body.compare_bilge
            if body.compare_bilge is not None
            else runtime.settings.compare_bilge_tokens
        )
        strict_rag = bool(runtime.settings.strict_rag)

        existing_messages = runtime.chat_store.get_messages(chat_id)
        updated_title: str | None = None
        if not existing_messages and session.title == "Yeni sohbet":
            updated_title = make_session_title(user_text)
            runtime.chat_store.update_session_meta(
                chat_id,
                title=updated_title,
                provider_id=provider_id,
                model=model_name,
            )

        user_msg = runtime.chat_store.add_message(chat_id, "user", user_text)
        history = filter_conversation_history(
            [
                ChatMessage(role=m.role, content=m.content)  # type: ignore[arg-type]
                for m in existing_messages
                if m.role in ("user", "assistant")
            ]
        )
        history.append(ChatMessage(role="user", content=user_text))

        cancel_event = runtime.register_cancel(chat_id)
        q: queue.Queue[str | None] = queue.Queue()

        def _worker() -> None:
            sources: list[SourceReference] = []
            accumulated: list[str] = []
            try:
                if updated_title is not None:
                    q.put(
                        _sse_event(
                            "session",
                            {"id": chat_id, "title": updated_title},
                        )
                    )
                q.put(
                    _sse_event("user_message", _serialize_message(user_msg))
                )

                if use_rag and not cancel_event.is_set():
                    q.put(
                        _sse_event(
                            "status",
                            {"text": "Yerel indekste ilgili parçalar aranıyor…"},
                        )
                    )
                    try:
                        sources = runtime.retrieve_sources(user_text)
                    except Exception as exc:
                        if info.kind == "api":
                            q.put(
                                _sse_event(
                                    "status",
                                    {"text": f"İndeks araması atlandı: {exc}"},
                                )
                            )
                        sources = []

                if cancel_event.is_set():
                    q.put(_sse_event("cancelled", {"chat_id": chat_id}))
                    return

                # Katı RAG kısa devre: eşiği geçen 0 parça varsa gereksiz model çağrısı yapma
                if use_rag and strict_rag and not sources:
                    metrics = runtime.compute_metrics(
                        question=user_text,
                        sources=[],
                        answer=STRICT_RAG_NOT_FOUND_MESSAGE,
                        compare_enabled=compare_bilge,
                        zero_with_bilge=True,
                    )
                    saved = runtime.chat_store.add_message(
                        chat_id,
                        "assistant",
                        STRICT_RAG_NOT_FOUND_MESSAGE,
                        sources=[],
                        usage=metrics,
                    )
                    q.put(_sse_event("delta", {"text": STRICT_RAG_NOT_FOUND_MESSAGE}))
                    q.put(_sse_event("done", _serialize_message(saved)))
                    return

                if sources:
                    q.put(
                        _sse_event(
                            "sources",
                            {"sources": [_serialize_source_ref(s) for s in sources]},
                        )
                    )

                q.put(
                    _sse_event("status", {"text": f"{info.label} yanıt üretiyor…"})
                )
                req = ProviderRequest(
                    messages=history,
                    model=model_name,
                    sources=sources,
                    strict_rag=use_rag and strict_rag,
                )

                for delta in provider.stream(req, cancel_event=cancel_event):
                    if cancel_event.is_set():
                        break
                    if delta:
                        accumulated.append(delta)
                        q.put(_sse_event("delta", {"text": delta}))

                full_text = "".join(accumulated)
                if full_text.strip():
                    metrics = runtime.compute_metrics(
                        question=user_text,
                        sources=sources,
                        answer=full_text,
                        compare_enabled=compare_bilge,
                    )
                    saved = runtime.chat_store.add_message(
                        chat_id,
                        "assistant",
                        full_text,
                        sources=sources,
                        usage=metrics,
                    )
                    q.put(_sse_event("done", _serialize_message(saved)))
                else:
                    q.put(
                        _sse_event(
                            "cancelled" if cancel_event.is_set() else "done",
                            {
                                "id": 0,
                                "session_id": chat_id,
                                "role": "assistant",
                                "content": "",
                                "sources": [_serialize_source_ref(s) for s in sources],
                                "usage": None,
                                "usage_display": "",
                            },
                        )
                    )
            except Exception as exc:
                if cancel_event.is_set():
                    full_text = "".join(accumulated)
                    if full_text.strip():
                        metrics = runtime.compute_metrics(
                            question=user_text,
                            sources=sources,
                            answer=full_text,
                            compare_enabled=compare_bilge,
                        )
                        saved = runtime.chat_store.add_message(
                            chat_id,
                            "assistant",
                            full_text,
                            sources=sources,
                            usage=metrics,
                        )
                        q.put(_sse_event("done", _serialize_message(saved)))
                    else:
                        q.put(_sse_event("cancelled", {"chat_id": chat_id}))
                else:
                    q.put(_sse_event("error", {"detail": str(exc)}))
            finally:
                runtime.clear_cancel(chat_id, cancel_event)
                q.put(None)

        threading.Thread(target=_worker, daemon=True).start()

        async def _stream() -> AsyncIterator[str]:
            try:
                while True:
                    if await request.is_disconnected():
                        cancel_event.set()
                        break
                    try:
                        item = await asyncio.to_thread(q.get, True, 0.15)
                    except queue.Empty:
                        continue
                    if item is None:
                        break
                    yield item
            finally:
                if await request.is_disconnected():
                    cancel_event.set()

        return StreamingResponse(_stream(), media_type="text/event-stream")

    @app.post("/api/search/images")
    async def api_search_images(body: ImageSearchBody) -> dict[str, Any]:
        query = body.query.strip()
        config = load_config(runtime.config_path)

        def _run() -> dict[str, Any]:
            with IndexStore(config.index.db) as store:
                total_indexed = store.count_image_embeddings()
                if not query or total_indexed == 0:
                    return {
                        "query": query,
                        "total_indexed": total_indexed,
                        "results": [],
                    }
                embedder = runtime.get_embedder(
                    config.model.name, config.model.device, config.model.dtype
                )
                vision_embedder = runtime.get_vision_embedder(
                    config.vision.adapter,
                    config.vision.vision_backbone,
                    config.vision.device,
                    config.vision.dtype,
                    config.vision.batch_size,
                )
                hits = search_image_index(
                    query,
                    store,
                    embedder,
                    vision_embedder,
                    k=body.k,
                )
            runtime.sync_tokenizer()
            return {
                "query": query,
                "total_indexed": total_indexed,
                "results": [
                    {
                        "path": item.path,
                        "filename": Path(item.path).name,
                        "score": round(float(item.score), 4),
                        "similarity_pct": round(
                            max(0.0, min(1.0, float(item.score))) * 100.0, 1
                        ),
                        "width": item.width,
                        "height": item.height,
                        "size": item.size,
                        "mtime": item.mtime,
                        "ocr_snippet": item.ocr_snippet,
                        "match_source": item.match_source,
                        "source_pdf": item.source_pdf,
                        "page_number": item.page_number,
                    }
                    for item in hits
                ],
            }

        try:
            return await asyncio.to_thread(_run)
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @app.get("/api/image-thumbnail")
    async def api_image_thumbnail(
        path: str = Query(..., min_length=1),
        size: int = Query(default=480, ge=64, le=1024),
    ) -> Response:
        config = load_config(runtime.config_path)
        with IndexStore(config.index.db) as store:
            record = store.get_image_embedding(path)
        if record is None:
            raise HTTPException(
                status_code=403,
                detail="Erişim reddedildi: yalnızca indekslenmiş görseller görüntülenebilir.",
            )

        target = Path(record.path)
        if not target.exists() or not target.is_file():
            raise HTTPException(
                status_code=404,
                detail="Görsel dosyası diskte bulunamadı.",
            )

        try:
            jpeg_bytes = await asyncio.to_thread(_render_thumbnail_jpeg, target, size)
        except Exception as exc:
            raise HTTPException(
                status_code=400,
                detail=f"Görsel önizlemesi oluşturulamadı: {exc}",
            ) from exc

        return Response(
            content=jpeg_bytes,
            media_type="image/jpeg",
            headers={"Cache-Control": "private, max-age=300"},
        )

    @app.post("/api/open-file")
    def open_file(body: OpenFileBody) -> dict[str, Any]:
        try:
            opened = open_local_file_path(body.path)
            return {"opened": True, "path": str(opened)}
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    return app


def main(argv: list[str] | None = None) -> None:
    """Kâşif yerel REST + SSE arka ucunu 127.0.0.1 üzerinde başlatır."""
    parser = argparse.ArgumentParser(description="Kâşif yerel FastAPI arka ucu")
    parser.add_argument("--host", default="127.0.0.1", help="Dinlenecek yerel adres")
    parser.add_argument("--port", type=int, default=8765, help="Dinlenecek yerel port")
    parser.add_argument(
        "--config",
        default="kasif.toml",
        help="kasif.toml yapılandırma dosyasının yolu",
    )
    args = parser.parse_args(argv)

    import uvicorn

    app = create_api_app(args.config)
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":  # pragma: no cover
    main()
