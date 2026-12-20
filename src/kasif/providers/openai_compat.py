"""Yerel / OpenAI uyumlu HTTP API sağlayıcısı (Ollama, LM Studio, uzak sunucular)."""

from __future__ import annotations

from dataclasses import dataclass
import json
import re
import threading
from typing import Any, Iterator
from urllib.parse import urlparse

import httpx

from kasif.providers.base import (
    REASONING_ONLY_FALLBACK_PREFIX,
    BaseProvider,
    ProviderError,
    ProviderInfo,
    ProviderRequest,
    TokenUsage,
    build_rag_context,
    build_system_prompt,
    filter_conversation_history,
)

DEFAULT_OPENAI_BASE_URL = "http://localhost:11434/v1"
DEFAULT_OPENAI_MODEL = "llama3.2"
DEFAULT_OPENAI_TIMEOUT = 300.0
DEFAULT_LOCAL_MIN_MAX_TOKENS = 2048

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.IGNORECASE | re.DOTALL)
_UNCLOSED_THINK_RE = re.compile(r"<think>.*$", re.IGNORECASE | re.DOTALL)
_LOCAL_PROXY_BYPASS_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})
_LOCAL_HOSTS = frozenset({"localhost", "127.0.0.1", "0.0.0.0", "::1"})


@dataclass(frozen=True)
class OpenAICompatConfig:
    """OpenAI uyumlu uç nokta yapılandırması."""

    base_url: str = DEFAULT_OPENAI_BASE_URL
    model: str = DEFAULT_OPENAI_MODEL
    api_key: str = ""
    timeout: float = DEFAULT_OPENAI_TIMEOUT
    thinking_enabled: bool = False
    max_tokens: int | None = None


def _normalize_base_url(base_url: str) -> str:
    cleaned = base_url.strip().rstrip("/")
    if not cleaned:
        return DEFAULT_OPENAI_BASE_URL
    return cleaned


def _extract_host_and_port(base_url: str) -> tuple[str, int | None]:
    normalized = _normalize_base_url(base_url)
    candidate = normalized if "://" in normalized else f"http://{normalized}"
    parsed = urlparse(candidate)
    host = (parsed.hostname or "").strip().lower()
    try:
        port = parsed.port
    except ValueError:
        port = None
    return host, port


def _is_local_base_url(base_url: str) -> bool:
    """Hedef base_url yerel loopback (localhost, 127.0.0.1, ::1) ise True döner."""
    host, _ = _extract_host_and_port(base_url)
    return host in _LOCAL_PROXY_BYPASS_HOSTS


def _should_trust_env(base_url: str) -> bool:
    """Yerel adreslerde sistem proxy'sini atlar (trust_env=False), uzak adreslerde korur."""
    return not _is_local_base_url(base_url)


def _is_local_or_ollama_url(base_url: str) -> bool:
    host, port = _extract_host_and_port(base_url)
    if host in _LOCAL_HOSTS or host.endswith(".local") or "ollama" in host:
        return True
    if port == 11434:
        return True
    return False


def _resolve_effective_max_tokens(base_url: str, configured: int | None) -> int | None:
    """Yerel model isteklerinde max_tokens değerinin en az 2048 olmasını garanti eder."""
    positive_configured = (
        int(configured) if configured is not None and int(configured) > 0 else None
    )
    if _is_local_or_ollama_url(base_url):
        if positive_configured is None:
            return DEFAULT_LOCAL_MIN_MAX_TOKENS
        return max(DEFAULT_LOCAL_MIN_MAX_TOKENS, positive_configured)
    return positive_configured


def _build_thinking_fallback_payloads(
    body: dict[str, Any],
    error_detail: str,
) -> list[dict[str, Any]]:
    """400/422 hatasında sunucunun desteklemediği düşünme alanlarını çıkararak yedek gövdeler üretir."""
    has_think = "think" in body
    has_effort = "reasoning_effort" in body
    if not has_think and not has_effort:
        return []

    detail_lower = error_detail.lower()
    mentions_think = "think" in detail_lower
    mentions_effort = "reasoning_effort" in detail_lower or "reasoning" in detail_lower

    drop_sequences: list[tuple[str, ...]]
    if has_think and has_effort:
        if mentions_think and not mentions_effort:
            drop_sequences = [("think",), ("think", "reasoning_effort")]
        elif mentions_effort and not mentions_think:
            drop_sequences = [("reasoning_effort",), ("think", "reasoning_effort")]
        else:
            drop_sequences = [
                ("think",),
                ("reasoning_effort",),
                ("think", "reasoning_effort"),
            ]
    elif has_think:
        drop_sequences = [("think",)]
    else:
        drop_sequences = [("reasoning_effort",)]

    return [
        {k: v for k, v in body.items() if k not in drop_keys}
        for drop_keys in drop_sequences
    ]


def _strip_think_blocks(text: str) -> tuple[str, str]:
    """<think>...</think> bloklarını ayırır; (temiz_icerik, cikarilan_dusunme) döndürür."""
    thoughts: list[str] = []

    def _collect(match: re.Match[str]) -> str:
        inner = match.group(0)
        inner = re.sub(r"^<think>", "", inner, flags=re.IGNORECASE)
        inner = re.sub(r"</think>$", "", inner, flags=re.IGNORECASE)
        cleaned_thought = inner.strip()
        if cleaned_thought:
            thoughts.append(cleaned_thought)
        return ""

    without_closed = _THINK_BLOCK_RE.sub(_collect, text)
    without_unclosed = _UNCLOSED_THINK_RE.sub(_collect, without_closed)
    return without_unclosed.lstrip(), "\n\n".join(thoughts).strip()


def _format_reasoning_only_fallback(reasoning_text: str) -> str:
    cleaned = " ".join(reasoning_text.split())
    if len(cleaned) > 1200:
        cleaned = cleaned[:1197].rstrip() + "..."
    return (
        f"{REASONING_ONLY_FALLBACK_PREFIX} Ayarlar'dan **Yerel Model Düşünme Modu**'nu "
        "kapalı tutup soruyu yeniden deneyebilir veya RAG parça sayısını azaltabilirsiniz.\n\n"
        f"{cleaned}"
    )


class _ThinkTagStreamFilter:
    """Akış (SSE) sırasında parça sınırlarına bölünmüş <think>...</think> bloklarını temizler."""

    _OPEN_TAG = "<think>"
    _CLOSE_TAG = "</think>"

    def __init__(self) -> None:
        self._in_think = False
        self._buf = ""
        self._leading_trim = True
        self.thoughts: list[str] = []

    def feed(self, chunk: str) -> str:
        if not chunk:
            return ""
        self._buf += chunk
        out: list[str] = []

        while self._buf:
            lower = self._buf.lower()
            if not self._in_think:
                idx = lower.find(self._OPEN_TAG)
                if idx != -1:
                    before = self._buf[:idx]
                    if before:
                        out.append(before)
                    self._buf = self._buf[idx + len(self._OPEN_TAG) :]
                    self._in_think = True
                    continue
                # Açılış etiketi parça sonunda yarıda kalmış olabilir (<thi ...)
                keep = self._partial_suffix_len(lower, self._OPEN_TAG)
                if keep:
                    emit = self._buf[:-keep]
                    self._buf = self._buf[-keep:]
                    if emit:
                        out.append(emit)
                    break
                out.append(self._buf)
                self._buf = ""
            else:
                idx = lower.find(self._CLOSE_TAG)
                if idx != -1:
                    thought_part = self._buf[:idx]
                    if thought_part:
                        self.thoughts.append(thought_part)
                    self._buf = self._buf[idx + len(self._CLOSE_TAG) :]
                    self._in_think = False
                    continue
                keep = self._partial_suffix_len(lower, self._CLOSE_TAG)
                if keep:
                    thought_part = self._buf[:-keep]
                    self._buf = self._buf[-keep:]
                    if thought_part:
                        self.thoughts.append(thought_part)
                    break
                self.thoughts.append(self._buf)
                self._buf = ""

        text = "".join(out)
        if self._leading_trim and text:
            stripped = text.lstrip()
            if stripped:
                self._leading_trim = False
                return stripped
            return ""
        return text

    def flush(self) -> str:
        if not self._buf:
            return ""
        rem = self._buf
        self._buf = ""
        if self._in_think:
            self.thoughts.append(rem)
            return ""
        if self._leading_trim:
            rem = rem.lstrip()
            if rem:
                self._leading_trim = False
        return rem

    @staticmethod
    def _partial_suffix_len(text: str, tag: str) -> int:
        max_len = min(len(text), len(tag) - 1)
        for length in range(max_len, 0, -1):
            if text.endswith(tag[:length]):
                return length
        return 0


def fetch_openai_models(
    base_url: str,
    api_key: str = "",
    *,
    timeout: float = 8.0,
) -> list[str]:
    """OpenAI uyumlu `/models` uç noktasından kullanılabilir model listesini çeker."""
    normalized_base = _normalize_base_url(base_url)
    url = f"{normalized_base}/models"
    headers = {"Accept": "application/json"}
    if api_key.strip():
        headers["Authorization"] = f"Bearer {api_key.strip()}"

    trust_env = _should_trust_env(normalized_base)
    try:
        with httpx.Client(timeout=timeout, trust_env=trust_env) as client:
            resp = client.get(url, headers=headers)
    except httpx.RequestError as exc:
        raise ProviderError(
            f"Sunucuya bağlanılamadı ({url}): {exc}. "
            "Ollama veya LM Studio'nun çalıştığından emin olun."
        ) from exc
    except OSError as exc:
        raise ProviderError(f"Bağlantı hatası ({url}): {exc}") from exc

    if resp.status_code >= 400:
        raise ProviderError(
            f"Model listesi alınamadı (HTTP {resp.status_code}): {resp.reason_phrase}"
        )

    try:
        payload = resp.json()
    except ValueError as exc:
        raise ProviderError("Sunucudan geçerli JSON model listesi alınamadı.") from exc

    items = payload.get("data") if isinstance(payload, dict) else None
    if not isinstance(items, list):
        return []
    models = sorted(
        {
            str(item["id"]).strip()
            for item in items
            if isinstance(item, dict) and item.get("id")
        }
    )
    return models


class OpenAICompatProvider(BaseProvider):
    """SSE streaming destekli Yerel / OpenAI uyumlu sohbet sağlayıcısı."""

    provider_id = "openai_compat"
    provider_label = "Yerel / OpenAI API"

    def __init__(self, config: OpenAICompatConfig | None = None) -> None:
        self.config = config or OpenAICompatConfig()

    def info(self) -> ProviderInfo:
        model = self.config.model.strip() or DEFAULT_OPENAI_MODEL
        return ProviderInfo(
            id=self.provider_id,
            label=self.provider_label,
            kind="api",
            available=True,
            default_model=model,
            models=(model,),
        )

    def _build_api_messages(
        self,
        request: ProviderRequest,
        *,
        model: str,
        thinking_enabled: bool,
    ) -> list[dict[str, str]]:
        system_text = request.system_prompt or build_system_prompt(
            has_rag=bool(request.sources),
            strict_rag=request.strict_rag,
        )
        if request.sources:
            rag_block = build_rag_context(request.sources)
            system_text = (
                f"{system_text}\n\n"
                f"Yerel arşivden getirilen ilgili belge parçaları:\n\n{rag_block}"
            )

        messages: list[dict[str, str]] = [{"role": "system", "content": system_text}]
        for msg in filter_conversation_history(request.messages):
            if msg.role == "system":
                continue
            messages.append({"role": msg.role, "content": msg.content})

        # Eski Ollama / Qwen3 şablonları için düşünme kapalıyken /no_think yönergesini ekle
        if not thinking_enabled and "qwen" in model.lower():
            for idx in range(len(messages) - 1, 0, -1):
                if messages[idx]["role"] == "user":
                    content = messages[idx]["content"]
                    if "/no_think" not in content and "/think" not in content:
                        messages[idx]["content"] = f"{content}\n/no_think"
                    break
        return messages

    def _open_completion_response(
        self,
        client: httpx.Client,
        url: str,
        body: dict[str, Any],
        headers: dict[str, str],
        *,
        base_url: str,
        model: str,
    ) -> httpx.Response:
        def _send(payload: dict[str, Any]) -> httpx.Response:
            http_req = client.build_request("POST", url, json=payload, headers=headers)
            return client.send(http_req, stream=True)

        def _read_error_and_close(resp: httpx.Response) -> tuple[int, str, str]:
            status = resp.status_code
            reason = resp.reason_phrase
            detail = ""
            try:
                detail = resp.read().decode("utf-8", errors="replace").strip()
            except Exception:
                pass
            finally:
                try:
                    resp.close()
                except Exception:
                    pass
            return status, reason, detail

        try:
            resp = _send(body)
        except httpx.RequestError as exc:
            raise ProviderError(
                f"API sunucusuna ulaşılamadı ({base_url}): {exc}. "
                "Ollama, LM Studio veya uzak sunucunun açık olduğunu doğrulayın."
            ) from exc
        except OSError as exc:
            raise ProviderError(f"Bağlantı hatası ({base_url}): {exc}") from exc

        if resp.status_code < 400:
            return resp

        status_code, reason, detail = _read_error_and_close(resp)

        # Sunucu `think` veya `reasoning_effort` alanını 400/422 ile reddederse güvenli fallback dene
        if status_code in (400, 422):
            for retry_body in _build_thinking_fallback_payloads(body, detail):
                try:
                    retry_resp = _send(retry_body)
                except httpx.RequestError as retry_exc:
                    raise ProviderError(
                        f"API sunucusuna ulaşılamadı ({base_url}): {retry_exc}. "
                        "Ollama, LM Studio veya uzak sunucunun açık olduğunu doğrulayın."
                    ) from retry_exc
                except OSError as retry_exc:
                    raise ProviderError(
                        f"Bağlantı hatası ({base_url}): {retry_exc}"
                    ) from retry_exc

                if retry_resp.status_code < 400:
                    return retry_resp

                status_code, reason, detail = _read_error_and_close(retry_resp)
                if status_code not in (400, 422):
                    break

        if status_code in (401, 403):
            raise ProviderError(
                f"Yetkilendirme hatası (HTTP {status_code}). Ayarlardaki API anahtarını kontrol edin."
            )
        if status_code == 404:
            raise ProviderError(
                f"Model veya uç nokta bulunamadı (HTTP 404, model: '{model}'). {detail}"
            )
        raise ProviderError(
            f"API isteği başarısız oldu (HTTP {status_code}): {detail or reason}"
        )

    def stream(
        self,
        request: ProviderRequest,
        *,
        cancel_event: threading.Event | None = None,
    ) -> Iterator[str]:
        base_url = _normalize_base_url(self.config.base_url)
        model = (request.model or self.config.model or DEFAULT_OPENAI_MODEL).strip()
        if not model:
            raise ProviderError(
                "Model adı boş. Ayarlar penceresinden bir model adı girin (ör. llama3.2)."
            )

        thinking_enabled = bool(self.config.thinking_enabled)
        url = f"{base_url}/chat/completions"
        body: dict[str, Any] = {
            "model": model,
            "messages": self._build_api_messages(
                request,
                model=model,
                thinking_enabled=thinking_enabled,
            ),
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        effective_max_tokens = _resolve_effective_max_tokens(
            base_url, self.config.max_tokens
        )
        if effective_max_tokens is not None:
            body["max_tokens"] = effective_max_tokens

        if _is_local_or_ollama_url(base_url):
            body["think"] = thinking_enabled
            if not thinking_enabled:
                body["reasoning_effort"] = "none"

        headers = {
            "Content-Type": "application/json",
            "Accept": "text/event-stream",
        }
        if self.config.api_key.strip():
            headers["Authorization"] = f"Bearer {self.config.api_key.strip()}"

        client = httpx.Client(
            timeout=self.config.timeout,
            trust_env=_should_trust_env(base_url),
        )
        response: httpx.Response | None = None
        done_event = threading.Event()

        try:
            response = self._open_completion_response(
                client,
                url,
                body,
                headers,
                base_url=base_url,
                model=model,
            )

            def _watch_cancel() -> None:
                if cancel_event is None:
                    return
                while not done_event.is_set():
                    if cancel_event.wait(0.08):
                        try:
                            if response is not None:
                                response.close()
                        except Exception:
                            pass
                        try:
                            client.close()
                        except Exception:
                            pass
                        return

            if cancel_event is not None:
                threading.Thread(target=_watch_cancel, daemon=True).start()

            content_type = (response.headers.get("Content-Type") or "").lower()
            # Sunucu akış yerine düz JSON döndürdüyse doğrudan oku
            if "application/json" in content_type and "event-stream" not in content_type:
                raw_json = response.read().decode("utf-8", errors="replace")
                text, reasoning, usage = self._extract_non_stream_text_and_usage(raw_json)
                if usage is not None:
                    request.usage = usage
                extracted_thought = ""
                if not thinking_enabled and text:
                    text, extracted_thought = _strip_think_blocks(text)
                if text.strip():
                    yield text
                else:
                    combined_reasoning = "\n\n".join(
                        p for p in (reasoning.strip(), extracted_thought.strip()) if p
                    )
                    if combined_reasoning:
                        yield _format_reasoning_only_fallback(combined_reasoning)
                return

            think_filter = None if thinking_enabled else _ThinkTagStreamFilter()
            emitted_any = False
            reasoning_parts: list[str] = []

            for raw_line in response.iter_lines():
                if cancel_event is not None and cancel_event.is_set():
                    break
                line = raw_line.strip()
                if not line or line.startswith(":"):
                    continue
                if line.startswith("data:"):
                    data_str = line[5:].strip()
                    if data_str == "[DONE]":
                        break
                    delta, reasoning_delta, usage = self._extract_sse_delta_and_usage(
                        data_str
                    )
                    if usage is not None:
                        request.usage = usage
                    if reasoning_delta:
                        reasoning_parts.append(reasoning_delta)
                    if delta:
                        out_piece = (
                            think_filter.feed(delta)
                            if think_filter is not None
                            else delta
                        )
                        if out_piece:
                            if out_piece.strip():
                                emitted_any = True
                            yield out_piece

            if think_filter is not None:
                tail = think_filter.flush()
                if tail:
                    if tail.strip():
                        emitted_any = True
                    yield tail
                if think_filter.thoughts:
                    reasoning_parts.extend(think_filter.thoughts)

            if not emitted_any and not (cancel_event is not None and cancel_event.is_set()):
                combined_reasoning = "".join(reasoning_parts).strip()
                if combined_reasoning:
                    yield _format_reasoning_only_fallback(combined_reasoning)
        except (httpx.HTTPError, OSError):
            if cancel_event is not None and cancel_event.is_set():
                return
            raise
        finally:
            done_event.set()
            if response is not None:
                try:
                    response.close()
                except Exception:
                    pass
            try:
                client.close()
            except Exception:
                pass

    @staticmethod
    def _parse_usage(raw_usage: Any) -> TokenUsage | None:
        if not isinstance(raw_usage, dict):
            return None

        def _int_or_none(val: Any) -> int | None:
            if val is None or isinstance(val, bool):
                return None
            try:
                return int(val)
            except (TypeError, ValueError):
                return None

        inp = _int_or_none(raw_usage.get("prompt_tokens"))
        if inp is None:
            inp = _int_or_none(raw_usage.get("input_tokens"))
        out = _int_or_none(raw_usage.get("completion_tokens"))
        if out is None:
            out = _int_or_none(raw_usage.get("output_tokens"))
        tot = _int_or_none(raw_usage.get("total_tokens"))
        if tot is None and (inp is not None or out is not None):
            tot = (inp or 0) + (out or 0)
        if inp is None and out is None and tot is None:
            return None
        return TokenUsage(input_tokens=inp, output_tokens=out, total_tokens=tot)

    @staticmethod
    def _extract_reasoning_field(container: dict[str, Any]) -> str:
        for key in ("reasoning", "reasoning_content", "thinking"):
            val = container.get(key)
            if isinstance(val, str) and val:
                return val
        return ""

    @classmethod
    def _extract_sse_delta_and_usage(
        cls, data_str: str
    ) -> tuple[str, str, TokenUsage | None]:
        try:
            payload: dict[str, Any] = json.loads(data_str)
        except json.JSONDecodeError:
            return "", "", None
        usage = cls._parse_usage(payload.get("usage"))
        choices = payload.get("choices")
        if not isinstance(choices, list) or not choices:
            return "", "", usage
        first = choices[0]
        if not isinstance(first, dict):
            return "", "", usage
        delta = first.get("delta")
        if isinstance(delta, dict):
            content = delta.get("content")
            reasoning = cls._extract_reasoning_field(delta)
            return (content if isinstance(content, str) else ""), reasoning, usage
        message = first.get("message")
        if isinstance(message, dict):
            content = message.get("content")
            reasoning = cls._extract_reasoning_field(message)
            return (content if isinstance(content, str) else ""), reasoning, usage
        return "", "", usage

    @classmethod
    def _extract_non_stream_text_and_usage(
        cls, raw_json: str
    ) -> tuple[str, str, TokenUsage | None]:
        try:
            payload: dict[str, Any] = json.loads(raw_json)
        except json.JSONDecodeError as exc:
            raise ProviderError("API yanıtı geçerli JSON değil.") from exc
        if "error" in payload:
            err = payload["error"]
            msg = err.get("message") if isinstance(err, dict) else str(err)
            raise ProviderError(f"API hatası: {msg}")
        usage = cls._parse_usage(payload.get("usage"))
        choices = payload.get("choices")
        if isinstance(choices, list) and choices:
            msg = choices[0].get("message")
            if isinstance(msg, dict):
                content = msg.get("content")
                reasoning = cls._extract_reasoning_field(msg)
                return (
                    content if isinstance(content, str) else "",
                    reasoning,
                    usage,
                )
        return "", "", usage
