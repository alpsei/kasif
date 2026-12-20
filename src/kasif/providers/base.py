"""Sağlayıcı temel arayüzü, veri modelleri ve RAG bağlam biçimlendiricileri."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
import re
import threading
from typing import Any, Iterator, Literal, Sequence


class ProviderError(RuntimeError):
    """Sağlayıcı çağrısı başarısız olduğunda yükseltilen kullanıcı dostu hata."""


@dataclass(frozen=True)
class TokenUsage:
    """Tek bir model çağrısına ait token kullanım istatistikleri."""

    input_tokens: int | None = None
    output_tokens: int | None = None
    total_tokens: int | None = None

    @property
    def effective_total(self) -> int | None:
        if self.total_tokens is not None:
            return self.total_tokens
        if self.input_tokens is not None or self.output_tokens is not None:
            return (self.input_tokens or 0) + (self.output_tokens or 0)
        return None

    def to_dict(self) -> dict[str, int | None]:
        return {
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "total_tokens": self.total_tokens,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> TokenUsage | None:
        if not isinstance(data, dict):
            return None

        def _opt_int(key: str) -> int | None:
            val = data.get(key)
            if val is None or isinstance(val, bool):
                return None
            try:
                return int(val)
            except (TypeError, ValueError):
                return None

        inp = _opt_int("input_tokens")
        out = _opt_int("output_tokens")
        tot = _opt_int("total_tokens")
        if inp is None and out is None and tot is None:
            return None
        return cls(input_tokens=inp, output_tokens=out, total_tokens=tot)


@dataclass(frozen=True)
class MessageTokenMetrics:
    """Bir asistan yanıtı için w-bilge ve (isteğe bağlı) wo-bilge token ölçümü."""

    with_bilge: TokenUsage | None = None
    without_bilge: TokenUsage | None = None
    compare_enabled: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "with_bilge": self.with_bilge.to_dict() if self.with_bilge else None,
            "without_bilge": (
                self.without_bilge.to_dict() if self.without_bilge else None
            ),
            "compare_enabled": self.compare_enabled,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> MessageTokenMetrics | None:
        if not isinstance(data, dict) or not data:
            return None
        wb = TokenUsage.from_dict(data.get("with_bilge"))
        wob = TokenUsage.from_dict(data.get("without_bilge"))
        compare = bool(data.get("compare_enabled", False))
        if wb is None and wob is None and not compare:
            return None
        return cls(with_bilge=wb, without_bilge=wob, compare_enabled=compare)

    def format_display(self, *, measuring_wo: bool = False) -> str:
        w_tot = self.with_bilge.effective_total if self.with_bilge else None
        w_text = f"{w_tot} token" if w_tot is not None else "—"
        if not self.compare_enabled:
            return f"w-bilge: {w_text}"
        wo_tot = self.without_bilge.effective_total if self.without_bilge else None
        if wo_tot is not None:
            wo_text = f"{wo_tot} token"
        elif measuring_wo:
            wo_text = "ölçülüyor…"
        else:
            wo_text = "—"
        base = f"w-bilge: {w_text}  |  wo-bilge: {wo_text}"
        if w_tot is not None and wo_tot is not None and wo_tot > 0 and wo_tot > w_tot:
            saved_pct = round((1.0 - (w_tot / wo_tot)) * 100)
            if saved_pct > 0:
                return f"{base} (%{saved_pct} tasarruf)"
        return base


@dataclass(frozen=True)
class ChatMessage:
    """Sohbet geçmişindeki tek bir mesaj."""

    role: Literal["system", "user", "assistant"]
    content: str


@dataclass(frozen=True)
class SourceReference:
    """Yerel indeksten (index.db) çekilen kaynak belge parçası."""

    path: str
    start_line: int
    end_line: int
    tur: str
    score: float
    snippet: str

    @property
    def filename(self) -> str:
        return Path(self.path).name or self.path

    @property
    def location_label(self) -> str:
        suffix = Path(self.path).suffix.lower()
        if suffix == ".pdf":
            unit = "Sayfa"
        elif suffix == ".pptx":
            unit = "Slayt"
        elif suffix == ".docx":
            unit = "Paragraf"
        elif suffix in (".html", ".htm"):
            unit = "Bölüm"
        else:
            unit = "Satır"

        if self.start_line == self.end_line:
            return f"{unit} {self.start_line}"
        return f"{unit} {self.start_line}–{self.end_line}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "start_line": self.start_line,
            "end_line": self.end_line,
            "tur": self.tur,
            "score": round(float(self.score), 4),
            "snippet": self.snippet,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SourceReference:
        return cls(
            path=str(data.get("path", "")),
            start_line=int(data.get("start_line", 1)),
            end_line=int(data.get("end_line", 1)),
            tur=str(data.get("tur", "belge")),
            score=float(data.get("score", 0.0)),
            snippet=str(data.get("snippet", "")),
        )


@dataclass(frozen=True)
class ProviderInfo:
    """Arayüzde listelenecek sağlayıcı meta bilgisi."""

    id: str
    label: str
    kind: Literal["cli", "api"]
    available: bool
    unavailable_reason: str = ""
    default_model: str = ""
    models: tuple[str, ...] = ()
    executable: str | None = None


STRICT_RAG_NOT_FOUND_MESSAGE = "Bu bilgi indekslenmiş belgelerinizde bulunamadı."

REASONING_ONLY_FALLBACK_PREFIX = (
    "> **Not:** Yerel model nihai yanıt içeriği üretmeden yalnızca düşünme (`reasoning`) "
    "çıktısı döndürdü."
)
_REASONING_ONLY_FALLBACK_RE = re.compile(
    r"^\s*>?\s*(?:\*\*|\*)?Not:(?:\*\*|\*)?\s*"
    r"Yerel model nihai yanıt içeriği üretmeden yalnızca düşünme\s*"
    r"\(`?reasoning`?\)\s*çıktısı döndürdü",
    re.IGNORECASE,
)


def is_reasoning_only_fallback(content: str) -> bool:
    """Asistan yanıtı yalnızca düşünme (reasoning-only) uyarı notu mu kontrol eder."""
    if not content:
        return False
    return bool(_REASONING_ONLY_FALLBACK_RE.match(content))


def filter_conversation_history(messages: Sequence[ChatMessage]) -> list[ChatMessage]:
    """Sonraki turlara gönderilmemesi gereken reasoning-only uyarı mesajlarını geçmişten süzer."""
    return [
        msg
        for msg in messages
        if not (msg.role == "assistant" and is_reasoning_only_fallback(msg.content))
    ]


@dataclass
class ProviderRequest:
    """Sağlayıcıya gönderilen sohbet isteği."""

    messages: list[ChatMessage]
    model: str = ""
    sources: list[SourceReference] = field(default_factory=list)
    system_prompt: str = ""
    strict_rag: bool = False
    usage: TokenUsage | None = None


def select_rag_sources(
    candidates: Sequence[SourceReference],
    *,
    dynamic: bool = True,
    min_score: float = 0.45,
) -> list[SourceReference]:
    """Dinamik modda yalnızca benzerlik eşiğinin üzerindeki parçaları seçer."""
    if not dynamic:
        return list(candidates)
    return [src for src in candidates if src.score >= min_score]


def build_system_prompt(*, has_rag: bool, strict_rag: bool = False) -> str:
    """Kâşif için net, Türkçe öncelikli ve araç/MCP çağırmayan sistem yönergesi oluşturur."""
    base = (
        "Sen Kâşif masaüstü asistanısın. Kullanıcının sorularını açık, doğru ve "
        "Türkçe olarak (kullanıcı başka dilde yazarsa o dilde) yanıtla. "
        "Yanıtlarında okunaklı Markdown biçimlendirmesi kullan. "
        "Harici araç veya MCP sunucusu çağırma; yalnızca verilen bağlam ve kendi bilginle yanıt ver."
    )
    if strict_rag:
        return (
            "Sen Kâşif masaüstü asistanısın. Harici araç veya MCP sunucusu çağırma.\n\n"
            "KESİN KURAL: Yalnızca aşağıda verilen yerel belge parçalarındaki bilgileri kullan. "
            "Sorunun cevabı bu parçalarda yer almıyorsa kendi genel bilginden hiçbir ekleme "
            f"veya açıklama yapma; yalnızca '{STRICT_RAG_NOT_FOUND_MESSAGE}' yanıtını ver. "
            "Cevap kaynaklarda yer alıyorsa ilgili dosya adı ve sayfa/satır bilgisini belirterek "
            "okunaklı Markdown ile yanıtla."
        )
    if has_rag:
        return (
            base
            + "\n\nAşağıda kullanıcının yerel belge arşivinden anlamsal arama ile "
            "getirilmiş kaynak parçalar verilmiştir. Yanıtını öncelikle bu kaynaklara "
            "dayandır, ilgili dosya adı ve sayfa/satır bilgisini belirt. "
            "Kaynaklarda yer almayan bir bilgi varsa bunu açıkça belirterek genel bilginle yardımcı olabilirsin."
        )
    return base


def build_rag_context(sources: Sequence[SourceReference]) -> str:
    """Kaynak belge parçalarını modele gönderilecek düzenli bağlam metnine çevirir."""
    if not sources:
        return ""
    blocks: list[str] = []
    for idx, src in enumerate(sources, start=1):
        blocks.append(
            f"[Kaynak {idx}] {src.filename} ({src.location_label}, skor: {src.score:.2f})\n"
            f"Yol: {src.path}\n"
            f"{src.snippet.strip()}"
        )
    return "\n\n---\n\n".join(blocks)


def format_conversation_prompt(
    request: ProviderRequest,
    *,
    max_history_messages: int = 8,
) -> str:
    """Tek seferlik CLI çağrıları için sistem yönergesi, RAG bağlamı ve geçmişi birleştirir."""
    sections: list[str] = []

    system_text = request.system_prompt or build_system_prompt(
        has_rag=bool(request.sources),
        strict_rag=request.strict_rag,
    )
    if system_text.strip():
        sections.append(f"Sistem yönergesi:\n{system_text.strip()}")

    if request.sources:
        rag_block = build_rag_context(request.sources)
        sections.append(f"Yerel arşivden getirilen ilgili belge parçaları:\n\n{rag_block}")

    non_system = [
        m for m in filter_conversation_history(request.messages) if m.role != "system"
    ]
    if len(non_system) > 1:
        history = non_system[:-1][-max_history_messages:]
        history_lines: list[str] = []
        for msg in history:
            role_label = "Kullanıcı" if msg.role == "user" else "Asistan"
            history_lines.append(f"{role_label}: {msg.content.strip()}")
        if history_lines:
            sections.append("Önceki sohbet bağlamı:\n" + "\n\n".join(history_lines))

    latest_user = ""
    for msg in reversed(non_system):
        if msg.role == "user":
            latest_user = msg.content.strip()
            break

    if latest_user:
        sections.append(f"Kullanıcı sorusu:\n{latest_user}")

    return "\n\n========================================\n\n".join(sections)


class BaseProvider(ABC):
    """Tüm sohbet sağlayıcılarının ortak sözleşmesi."""

    @abstractmethod
    def info(self) -> ProviderInfo:
        """Sağlayıcı durumunu ve model seçeneklerini döndürür."""

    @abstractmethod
    def stream(
        self,
        request: ProviderRequest,
        *,
        cancel_event: threading.Event | None = None,
    ) -> Iterator[str]:
        """Yanıtı metin parçaları (delta) halinde akış olarak üretir."""
