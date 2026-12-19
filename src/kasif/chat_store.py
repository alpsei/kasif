"""Sohbet geçmişi (chat.db) ve masaüstü sağlayıcı ayarları (chat_settings.json)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
import threading
from typing import Any, Sequence

from kasif.providers.base import MessageTokenMetrics, SourceReference
from kasif.providers.openai_compat import (
    DEFAULT_OPENAI_BASE_URL,
    DEFAULT_OPENAI_MODEL,
    OpenAICompatConfig,
)

_CHAT_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS sessions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    title TEXT NOT NULL,
    provider_id TEXT NOT NULL,
    model TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id INTEGER NOT NULL,
    role TEXT NOT NULL,
    content TEXT NOT NULL,
    sources_json TEXT NOT NULL DEFAULT '[]',
    usage_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL,
    FOREIGN KEY (session_id) REFERENCES sessions(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_messages_session_id ON messages(session_id, id);
CREATE INDEX IF NOT EXISTS idx_sessions_updated ON sessions(updated_at DESC);
"""


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


DEFAULT_RAG_TOP_K = 8
DEFAULT_RAG_MIN_SCORE = 0.45


@dataclass
class ChatSettings:
    """Masaüstü sohbet ve sağlayıcı yapılandırması (index.db yanında JSON olarak saklanır)."""

    active_provider: str = "claude"
    cli_models: dict[str, str] = field(default_factory=dict)
    openai_base_url: str = DEFAULT_OPENAI_BASE_URL
    openai_model: str = DEFAULT_OPENAI_MODEL
    openai_api_key: str = ""
    rag_top_k: int = DEFAULT_RAG_TOP_K
    rag_dynamic: bool = True
    rag_min_score: float = DEFAULT_RAG_MIN_SCORE
    rag_for_cli: bool = True
    strict_rag: bool = False
    compare_bilge_tokens: bool = False
    local_thinking_enabled: bool = False
    model_paths: dict[str, str] = field(default_factory=dict)

    def openai_config(self) -> OpenAICompatConfig:
        return OpenAICompatConfig(
            base_url=self.openai_base_url or DEFAULT_OPENAI_BASE_URL,
            model=self.openai_model or DEFAULT_OPENAI_MODEL,
            api_key=self.openai_api_key,
            thinking_enabled=self.local_thinking_enabled,
        )

    def model_for_provider(self, provider_id: str) -> str:
        if provider_id == "openai_compat":
            return self.openai_model or DEFAULT_OPENAI_MODEL
        return self.cli_models.get(provider_id, "")

    def set_model_for_provider(self, provider_id: str, model: str) -> None:
        if provider_id == "openai_compat":
            self.openai_model = model.strip() or DEFAULT_OPENAI_MODEL
        else:
            self.cli_models[provider_id] = model.strip()


def load_chat_settings(path: str | Path) -> ChatSettings:
    """Ayar dosyasını okur; yoksa varsayılanları döndürür."""
    settings_path = Path(path)
    if not settings_path.exists():
        return ChatSettings()
    try:
        raw: dict[str, Any] = json.loads(settings_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return ChatSettings()

    cli_models = raw.get("cli_models")
    if not isinstance(cli_models, dict):
        cli_models = {}
    clean_cli_models = {str(k): str(v) for k, v in cli_models.items()}

    raw_model_paths = raw.get("model_paths")
    if not isinstance(raw_model_paths, dict):
        raw_model_paths = {}
    clean_model_paths = {
        str(k): str(v).strip()
        for k, v in raw_model_paths.items()
        if isinstance(k, str) and str(v).strip()
    }

    try:
        rag_top_k = max(1, min(20, int(raw.get("rag_top_k", DEFAULT_RAG_TOP_K))))
    except (TypeError, ValueError):
        rag_top_k = DEFAULT_RAG_TOP_K

    try:
        rag_min_score = max(
            0.10, min(0.95, float(raw.get("rag_min_score", DEFAULT_RAG_MIN_SCORE)))
        )
    except (TypeError, ValueError):
        rag_min_score = DEFAULT_RAG_MIN_SCORE

    return ChatSettings(
        active_provider=str(raw.get("active_provider", "claude")),
        cli_models=clean_cli_models,
        openai_base_url=str(raw.get("openai_base_url", DEFAULT_OPENAI_BASE_URL)),
        openai_model=str(raw.get("openai_model", DEFAULT_OPENAI_MODEL)),
        openai_api_key=str(raw.get("openai_api_key", "")),
        rag_top_k=rag_top_k,
        rag_dynamic=bool(raw.get("rag_dynamic", True)),
        rag_min_score=round(rag_min_score, 2),
        rag_for_cli=bool(raw.get("rag_for_cli", True)),
        strict_rag=bool(raw.get("strict_rag", False)),
        compare_bilge_tokens=bool(raw.get("compare_bilge_tokens", False)),
        local_thinking_enabled=bool(raw.get("local_thinking_enabled", False)),
        model_paths=clean_model_paths,
    )


def save_chat_settings(settings: ChatSettings, path: str | Path) -> Path:
    """Ayarları diske atomik ve UTF-8 olarak kaydeder."""
    settings_path = Path(path)
    settings_path.parent.mkdir(parents=True, exist_ok=True)
    settings_path.write_text(
        json.dumps(asdict(settings), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return settings_path


@dataclass(frozen=True)
class ChatSessionRecord:
    """Kayıtlı sohbet oturumu özeti."""

    id: int
    title: str
    provider_id: str
    model: str
    created_at: str
    updated_at: str


@dataclass(frozen=True)
class StoredChatMessage:
    """Veritabanında saklanan tek bir sohbet mesajı, kaynakları ve token metrikleri."""

    id: int
    session_id: int
    role: str
    content: str
    sources: tuple[SourceReference, ...]
    created_at: str
    usage: MessageTokenMetrics | None = None


def make_session_title(first_message: str, max_len: int = 44) -> str:
    """İlk kullanıcı mesajından kısa ve anlaşılır sohbet başlığı üretir."""
    clean = " ".join(first_message.split())
    if not clean:
        return "Yeni sohbet"
    if len(clean) <= max_len:
        return clean
    return clean[: max_len - 1].rstrip() + "…"


class ChatStore:
    """index.db'den ayrı olarak sohbet oturumlarını ve mesajlarını saklayan SQLite deposu."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = str(db_path)
        if self.db_path != ":memory:":
            Path(self.db_path).resolve().parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA foreign_keys = ON;")
            self._conn.executescript(_CHAT_SCHEMA_SQL)
            # Eski chat.db dosyalarını güvenli biçimde usage_json sütununa yükselt
            cols = {
                str(row["name"])
                for row in self._conn.execute("PRAGMA table_info(messages)").fetchall()
            }
            if "usage_json" not in cols:
                self._conn.execute(
                    "ALTER TABLE messages ADD COLUMN usage_json TEXT NOT NULL DEFAULT '{}'"
                )

    def __enter__(self) -> ChatStore:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def create_session(
        self,
        title: str = "Yeni sohbet",
        *,
        provider_id: str = "claude",
        model: str = "",
    ) -> ChatSessionRecord:
        now = _utc_now_iso()
        with self._lock:
            with self._conn:
                cursor = self._conn.execute(
                    """
                    INSERT INTO sessions (title, provider_id, model, created_at, updated_at)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (title, provider_id, model, now, now),
                )
                session_id = int(cursor.lastrowid)
        return ChatSessionRecord(
            id=session_id,
            title=title,
            provider_id=provider_id,
            model=model,
            created_at=now,
            updated_at=now,
        )

    def list_sessions(self) -> list[ChatSessionRecord]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT id, title, provider_id, model, created_at, updated_at
                FROM sessions
                ORDER BY updated_at DESC, id DESC
                """
            ).fetchall()
        return [
            ChatSessionRecord(
                id=int(row["id"]),
                title=str(row["title"]),
                provider_id=str(row["provider_id"]),
                model=str(row["model"]),
                created_at=str(row["created_at"]),
                updated_at=str(row["updated_at"]),
            )
            for row in rows
        ]

    def get_session(self, session_id: int) -> ChatSessionRecord | None:
        with self._lock:
            row = self._conn.execute(
                """
                SELECT id, title, provider_id, model, created_at, updated_at
                FROM sessions
                WHERE id = ?
                """,
                (session_id,),
            ).fetchone()
        if row is None:
            return None
        return ChatSessionRecord(
            id=int(row["id"]),
            title=str(row["title"]),
            provider_id=str(row["provider_id"]),
            model=str(row["model"]),
            created_at=str(row["created_at"]),
            updated_at=str(row["updated_at"]),
        )

    def update_session_meta(
        self,
        session_id: int,
        *,
        title: str | None = None,
        provider_id: str | None = None,
        model: str | None = None,
    ) -> None:
        now = _utc_now_iso()
        fields: list[str] = ["updated_at = ?"]
        values: list[Any] = [now]
        if title is not None:
            fields.append("title = ?")
            values.append(title)
        if provider_id is not None:
            fields.append("provider_id = ?")
            values.append(provider_id)
        if model is not None:
            fields.append("model = ?")
            values.append(model)
        values.append(session_id)
        with self._lock:
            with self._conn:
                self._conn.execute(
                    f"UPDATE sessions SET {', '.join(fields)} WHERE id = ?",
                    values,
                )

    def delete_session(self, session_id: int) -> bool:
        with self._lock:
            with self._conn:
                cursor = self._conn.execute(
                    "DELETE FROM sessions WHERE id = ?", (session_id,)
                )
        return cursor.rowcount > 0

    def add_message(
        self,
        session_id: int,
        role: str,
        content: str,
        *,
        sources: Sequence[SourceReference] = (),
        usage: MessageTokenMetrics | None = None,
    ) -> StoredChatMessage:
        now = _utc_now_iso()
        sources_json = json.dumps(
            [src.to_dict() for src in sources], ensure_ascii=False
        )
        usage_json = json.dumps(
            usage.to_dict() if usage is not None else {}, ensure_ascii=False
        )
        with self._lock:
            with self._conn:
                cursor = self._conn.execute(
                    """
                    INSERT INTO messages (session_id, role, content, sources_json, usage_json, created_at)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (session_id, role, content, sources_json, usage_json, now),
                )
                msg_id = int(cursor.lastrowid)
                self._conn.execute(
                    "UPDATE sessions SET updated_at = ? WHERE id = ?",
                    (now, session_id),
                )
        return StoredChatMessage(
            id=msg_id,
            session_id=session_id,
            role=role,
            content=content,
            sources=tuple(sources),
            created_at=now,
            usage=usage,
        )

    def update_message_usage(
        self, message_id: int, usage: MessageTokenMetrics
    ) -> None:
        usage_json = json.dumps(usage.to_dict(), ensure_ascii=False)
        with self._lock:
            with self._conn:
                self._conn.execute(
                    "UPDATE messages SET usage_json = ? WHERE id = ?",
                    (usage_json, message_id),
                )

    def get_messages(self, session_id: int) -> list[StoredChatMessage]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT id, session_id, role, content, sources_json, usage_json, created_at
                FROM messages
                WHERE session_id = ?
                ORDER BY id ASC
                """,
                (session_id,),
            ).fetchall()

        messages: list[StoredChatMessage] = []
        for row in rows:
            try:
                raw_sources = json.loads(row["sources_json"] or "[]")
            except json.JSONDecodeError:
                raw_sources = []
            sources = tuple(
                SourceReference.from_dict(item)
                for item in raw_sources
                if isinstance(item, dict)
            )
            try:
                raw_usage = json.loads(row["usage_json"] or "{}")
            except json.JSONDecodeError:
                raw_usage = {}
            usage = MessageTokenMetrics.from_dict(raw_usage)
            messages.append(
                StoredChatMessage(
                    id=int(row["id"]),
                    session_id=int(row["session_id"]),
                    role=str(row["role"]),
                    content=str(row["content"]),
                    sources=sources,
                    created_at=str(row["created_at"]),
                    usage=usage,
                )
            )
        return messages
