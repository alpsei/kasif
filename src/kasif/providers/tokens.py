"""CLI sistem/araç yükünden bağımsız, gerçek veri (payload) token sayacı."""

from __future__ import annotations

from pathlib import Path
import threading
from typing import Any, Sequence

from kasif.providers.base import (
    MessageTokenMetrics,
    SourceReference,
    TokenUsage,
    build_rag_context,
)


def _approx_token_count(text: str) -> int:
    if not text:
        return 0
    return max(1, round(len(text) / 4))


def count_tokens(text: str, *, tokenizer: Any | None = None) -> int:
    """Metnin token sayısını yerel Bilge tokenizer, tiktoken veya len/4 yedeğiyle hesaplar."""
    if not text:
        return 0

    if tokenizer is not None:
        try:
            # Hugging Face AutoTokenizer / SentenceTransformer tokenizer
            encoded = tokenizer.encode(text, add_special_tokens=False)
            return len(encoded)
        except TypeError:
            try:
                # tiktoken Encoding veya özel encode(text) arayüzü
                encoded = tokenizer.encode(text)
                return len(encoded)
            except Exception:
                pass
        except Exception:
            pass

    return _approx_token_count(text)


class LocalTokenCounter:
    """Bilge tokenizer'ını (yoksa tiktoken / len/4 yedeğini) önbellekli ve thread-safe kullanır."""

    def __init__(self, *, tokenizer: Any | None = None) -> None:
        self._lock = threading.Lock()
        self._tokenizer: Any | None = tokenizer
        self._resolved_key: str | None = "injected" if tokenizer is not None else None
        self._corpus_cache_key: tuple[str, float, int, int] | None = None
        self._corpus_cache_tokens: int = 0

    def attach_tokenizer(self, tokenizer: Any | None) -> None:
        """Hâlihazırda bellekte yüklü bir Bilge tokenizer varsa doğrudan onu bağlar."""
        if tokenizer is None:
            return
        with self._lock:
            self._tokenizer = tokenizer
            self._resolved_key = "attached"

    def resolve_tokenizer(self, model_name_or_path: str | Path | None = None) -> Any | None:
        """Öncelik: yüklü Bilge tokenizer -> yerel Bilge dizini -> tiktoken -> None (len/4)."""
        key = str(model_name_or_path or "")
        with self._lock:
            if self._tokenizer is not None and self._resolved_key in (
                "injected",
                "attached",
                key,
            ):
                return self._tokenizer

            # 1. Yerel Bilge model klasörü varsa yalnızca tokenizer dosyalarını çevrimdışı yükle
            if model_name_or_path:
                local_dir = Path(model_name_or_path).expanduser()
                if local_dir.exists() and local_dir.is_dir():
                    try:
                        from transformers import AutoTokenizer

                        tok = AutoTokenizer.from_pretrained(
                            str(local_dir),
                            local_files_only=True,
                            trust_remote_code=True,
                        )
                        self._tokenizer = tok
                        self._resolved_key = key
                        return tok
                    except Exception:
                        pass

            # 2. tiktoken kuruluysa kullan
            try:
                import tiktoken

                enc = tiktoken.get_encoding("cl100k_base")
                self._tokenizer = enc
                self._resolved_key = key
                return enc
            except Exception:
                pass

            self._resolved_key = key
            return None

    def count(
        self,
        text: str,
        *,
        model_name_or_path: str | Path | None = None,
    ) -> int:
        if not text:
            return 0
        tok = self.resolve_tokenizer(model_name_or_path)
        return count_tokens(text, tokenizer=tok)

    def count_corpus_tokens(
        self,
        *,
        db_path: Path,
        chunk_count: int,
        chunk_texts_loader: Any,
        model_name_or_path: str | Path | None = None,
    ) -> int:
        """index.db içindeki tüm parçaların toplam token sayısını önbellekli hesaplar."""
        if chunk_count <= 0:
            return 0

        try:
            stat = db_path.stat()
            cache_key = (str(db_path.resolve()), stat.st_mtime, stat.st_size, chunk_count)
        except OSError:
            cache_key = None

        with self._lock:
            if cache_key is not None and self._corpus_cache_key == cache_key:
                return self._corpus_cache_tokens

        tok = self.resolve_tokenizer(model_name_or_path)
        texts: Sequence[str] = chunk_texts_loader()
        total = sum(count_tokens(t, tokenizer=tok) for t in texts)

        if cache_key is not None:
            with self._lock:
                self._corpus_cache_key = cache_key
                self._corpus_cache_tokens = total
        return total


def compute_payload_token_metrics(
    *,
    question: str,
    selected_sources: Sequence[SourceReference],
    answer: str,
    compare_enabled: bool = False,
    all_corpus_texts: Sequence[str] | None = None,
    corpus_tokens: int | None = None,
    tokenizer: Any | None = None,
) -> MessageTokenMetrics:
    """CLI yükünden arındırılmış gerçek veri (payload) w-bilge ve wo-bilge token ölçümü.

    - w-bilge  = soru + Bilge RAG'ın seçtiği parçalar + model yanıtı
    - wo-bilge = soru + index.db içindeki tüm belge parçaları + model yanıtı
    """
    question_tokens = count_tokens(question, tokenizer=tokenizer)
    rag_context = build_rag_context(selected_sources) if selected_sources else ""
    rag_tokens = count_tokens(rag_context, tokenizer=tokenizer) if rag_context else 0
    answer_tokens = count_tokens(answer, tokenizer=tokenizer)

    w_input = question_tokens + rag_tokens
    w_usage = TokenUsage(
        input_tokens=w_input,
        output_tokens=answer_tokens,
        total_tokens=w_input + answer_tokens,
    )

    wo_usage: TokenUsage | None = None
    if compare_enabled:
        if corpus_tokens is not None:
            total_corpus = max(0, int(corpus_tokens))
        else:
            total_corpus = sum(
                count_tokens(text, tokenizer=tokenizer)
                for text in (all_corpus_texts or ())
            )
        wo_input = question_tokens + total_corpus
        wo_usage = TokenUsage(
            input_tokens=wo_input,
            output_tokens=answer_tokens,
            total_tokens=wo_input + answer_tokens,
        )

    return MessageTokenMetrics(
        with_bilge=w_usage,
        without_bilge=wo_usage,
        compare_enabled=compare_enabled,
    )
