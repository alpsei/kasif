"""Arayüzü dondurmayan QThread tabanlı indeksleme, dinamik RAG ve yerel payload token ölçümü işçileri."""

from __future__ import annotations

from pathlib import Path
import threading
from typing import Callable

from PySide6.QtCore import QThread, Signal

from kasif.config import load_config
from kasif.embed import BilgeEmbedder, Embedder
from kasif.indexer import IndexStats, ara as search_index, sync_targets
from kasif.providers.base import (
    STRICT_RAG_NOT_FOUND_MESSAGE,
    BaseProvider,
    ChatMessage,
    MessageTokenMetrics,
    ProviderRequest,
    SourceReference,
    TokenUsage,
    select_rag_sources,
)
from kasif.providers.openai_compat import fetch_openai_models
from kasif.providers.tokens import LocalTokenCounter, compute_payload_token_metrics
from kasif.store import IndexStore


class EmbedderCache:
    """BİLGE embedding modelini ve yerel token sayacını oturum boyunca bellekte yeniden kullanır."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._embedder: Embedder | None = None
        self._model_key: tuple[str, str, str] | None = None
        self.token_counter = LocalTokenCounter()

    def get_or_create(
        self,
        model_name: str,
        device: str,
        dtype: str,
        *,
        factory: Callable[[], Embedder] | None = None,
    ) -> Embedder:
        key = (model_name, device, dtype)
        with self._lock:
            if self._embedder is not None and self._model_key == key:
                return self._embedder
            self._embedder = (
                factory()
                if factory is not None
                else BilgeEmbedder(model_name, device=device, dtype=dtype)
            )
            self._model_key = key
            return self._embedder

    def sync_tokenizer_from_loaded_embedder(self) -> None:
        """Yüklenmiş BilgeEmbedder varsa onun tokenizer'ını yerel token sayacına bağlar."""
        with self._lock:
            emb = self._embedder
        model_obj = getattr(emb, "_model", None)
        tokenizer = getattr(model_obj, "tokenizer", None)
        if tokenizer is not None:
            self.token_counter.attach_tokenizer(tokenizer)


class IndexWorker(QThread):
    """kasif.toml içindeki klasör ve dosyaları arka planda indeksler."""

    progress = Signal(int, int, str)
    status = Signal(str)
    finished_ok = Signal(object)
    failed = Signal(str)

    def __init__(
        self,
        config_path: Path,
        embedder_cache: EmbedderCache,
        *,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.config_path = config_path
        self.embedder_cache = embedder_cache

    def run(self) -> None:
        try:
            config = load_config(self.config_path)
            self.status.emit("Embedding modeli hazırlanıyor...")
            embedder = self.embedder_cache.get_or_create(
                config.model.name, config.model.device, config.model.dtype
            )
            self.status.emit("Dosyalar taranıyor...")

            def _on_progress(current: int, total: int, filename: str) -> None:
                self.progress.emit(current, total, filename)

            with IndexStore(config.index.db) as store:
                stats: IndexStats = sync_targets(
                    config.index.folders,
                    store,
                    embedder,
                    min_words=config.chunk.min_words,
                    max_words=config.chunk.max_words,
                    overlap_words=config.chunk.overlap_words,
                    progress_callback=_on_progress,
                )
            self.embedder_cache.sync_tokenizer_from_loaded_embedder()
            self.finished_ok.emit(stats)
        except Exception as exc:
            self.failed.emit(str(exc))


class ChatWorker(QThread):
    """Dinamik RAG araması, akış ve gerçek veri (payload) w/wo Bilge token ölçümünü yürütür."""

    status_changed = Signal(str)
    sources_ready = Signal(list)
    chunk_received = Signal(str)
    finished_ok = Signal(str, list, object)
    failed = Signal(str)

    def __init__(
        self,
        *,
        provider: BaseProvider,
        messages: list[ChatMessage],
        model: str,
        use_rag: bool,
        rag_top_k: int,
        rag_dynamic: bool = True,
        rag_min_score: float = 0.45,
        strict_rag: bool = False,
        compare_bilge: bool = False,
        config_path: Path,
        embedder_cache: EmbedderCache,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.provider = provider
        self.messages = list(messages)
        self.model = model
        self.use_rag = use_rag
        self.rag_top_k = rag_top_k
        self.rag_dynamic = rag_dynamic
        self.rag_min_score = rag_min_score
        self.strict_rag = strict_rag
        self.compare_bilge = compare_bilge
        self.config_path = config_path
        self.embedder_cache = embedder_cache
        self._cancel_event = threading.Event()

    def stop(self) -> None:
        self._cancel_event.set()

    @property
    def was_cancelled(self) -> bool:
        return self._cancel_event.is_set()

    def _retrieve_sources(self, query: str) -> list[SourceReference]:
        if not query.strip():
            return []
        config = load_config(self.config_path)
        with IndexStore(config.index.db) as store:
            if store.count_chunks() == 0:
                return []
            self.status_changed.emit("Yerel indekste ilgili parçalar aranıyor...")
            embedder = self.embedder_cache.get_or_create(
                config.model.name, config.model.device, config.model.dtype
            )
            hits = search_index(
                query,
                store,
                embedder,
                tur="hepsi",
                k=max(1, self.rag_top_k),
            )
        self.embedder_cache.sync_tokenizer_from_loaded_embedder()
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
            dynamic=self.rag_dynamic,
            min_score=self.rag_min_score,
        )

    def _compute_metrics(
        self,
        *,
        question: str,
        sources: list[SourceReference],
        answer: str,
    ) -> MessageTokenMetrics | None:
        if not answer.strip():
            return None
        try:
            config = load_config(self.config_path)
            model_path = config.model.name
            db_path = config.index.db
        except Exception:
            model_path = None
            db_path = None

        self.embedder_cache.sync_tokenizer_from_loaded_embedder()
        counter = self.embedder_cache.token_counter
        tokenizer = counter.resolve_tokenizer(model_path)

        corpus_tokens: int | None = None
        if self.compare_bilge and db_path is not None:
            try:
                with IndexStore(db_path) as store:
                    chunk_count = store.count_chunks()
                    if str(db_path) == ":memory:":
                        corpus_tokens = sum(
                            counter.count(t, model_name_or_path=model_path)
                            for t in store.get_all_chunk_texts()
                        )
                    else:
                        corpus_tokens = counter.count_corpus_tokens(
                            db_path=db_path,
                            chunk_count=chunk_count,
                            chunk_texts_loader=store.get_all_chunk_texts,
                            model_name_or_path=model_path,
                        )
            except Exception:
                corpus_tokens = 0

        return compute_payload_token_metrics(
            question=question,
            selected_sources=sources,
            answer=answer,
            compare_enabled=self.compare_bilge,
            corpus_tokens=corpus_tokens,
            tokenizer=tokenizer,
        )

    def run(self) -> None:
        sources: list[SourceReference] = []
        accumulated: list[str] = []
        latest_user = ""
        for msg in reversed(self.messages):
            if msg.role == "user":
                latest_user = msg.content
                break

        try:
            if self.use_rag and latest_user and not self._cancel_event.is_set():
                try:
                    sources = self._retrieve_sources(latest_user)
                except Exception as exc:
                    if self.provider.info().kind == "api":
                        self.status_changed.emit(f"İndeks araması atlandı: {exc}")
                    sources = []

            if self._cancel_event.is_set():
                self.finished_ok.emit("", sources, None)
                return

            # Katı RAG modunda eşiği geçen hiç parça yoksa modele gereksiz çağrı yapma
            if self.use_rag and self.strict_rag and not sources:
                metrics = self._compute_metrics(
                    question=latest_user,
                    sources=[],
                    answer=STRICT_RAG_NOT_FOUND_MESSAGE,
                )
                zero_metrics = MessageTokenMetrics(
                    with_bilge=TokenUsage(input_tokens=0, output_tokens=0, total_tokens=0),
                    without_bilge=metrics.without_bilge if metrics else None,
                    compare_enabled=self.compare_bilge,
                )
                self.chunk_received.emit(STRICT_RAG_NOT_FOUND_MESSAGE)
                self.finished_ok.emit(STRICT_RAG_NOT_FOUND_MESSAGE, [], zero_metrics)
                return

            if sources:
                self.sources_ready.emit(sources)

            self.status_changed.emit(f"{self.provider.info().label} yanıt üretiyor...")
            request = ProviderRequest(
                messages=self.messages,
                model=self.model,
                sources=sources,
                strict_rag=self.use_rag and self.strict_rag,
            )

            for delta in self.provider.stream(request, cancel_event=self._cancel_event):
                if self._cancel_event.is_set():
                    break
                if delta:
                    accumulated.append(delta)
                    self.chunk_received.emit(delta)

            full_text = "".join(accumulated)
            metrics = self._compute_metrics(
                question=latest_user,
                sources=sources,
                answer=full_text,
            )
            self.finished_ok.emit(full_text, sources, metrics)
        except Exception as exc:
            if self._cancel_event.is_set():
                full_text = "".join(accumulated)
                metrics = self._compute_metrics(
                    question=latest_user,
                    sources=sources,
                    answer=full_text,
                )
                self.finished_ok.emit(full_text, sources, metrics)
            else:
                self.failed.emit(str(exc))


class ModelProbeWorker(QThread):
    """Ayarlar penceresinde OpenAI uyumlu sunucudaki modelleri arka planda sorgular."""

    models_loaded = Signal(list)
    failed = Signal(str)

    def __init__(self, base_url: str, api_key: str, *, parent=None) -> None:
        super().__init__(parent)
        self.base_url = base_url
        self.api_key = api_key

    def run(self) -> None:
        try:
            models = fetch_openai_models(self.base_url, self.api_key)
            self.models_loaded.emit(models)
        except Exception as exc:
            self.failed.emit(str(exc))
