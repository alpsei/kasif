"""Kâşif yerel FastAPI + SSE arka ucu (src/kasif/api.py) birim ve akış testleri."""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
from typing import Any

from fastapi.testclient import TestClient
import pytest

from kasif.api import create_api_app
from kasif.embed import FakeEmbedder
from kasif.providers.base import (
    STRICT_RAG_NOT_FOUND_MESSAGE,
    BaseProvider,
    ProviderInfo,
    ProviderRequest,
)
from kasif.providers.registry import ProviderRegistry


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


class _StreamingFakeProvider(BaseProvider):
    def __init__(self, chunks: list[str]) -> None:
        self.chunks = chunks
        self.calls: list[ProviderRequest] = []

    def info(self) -> ProviderInfo:
        return ProviderInfo(
            id="claude",
            label="Claude CLI",
            kind="cli",
            available=True,
            default_model="Varsayılan",
            models=("Varsayılan", "sonnet"),
            executable="C:/bin/claude.exe",
        )

    def stream(self, request: ProviderRequest, *, cancel_event=None):
        self.calls.append(request)
        for part in self.chunks:
            if cancel_event is not None and cancel_event.is_set():
                break
            yield part


def test_api_health_providers_settings_sources_and_reindex_sse(tmp_path: Path) -> None:
    docs_dir = tmp_path / "belgeler"
    docs_dir.mkdir()
    doc = docs_dir / "kyk.md"
    doc.write_text(
        "# KYK Yurt Başvurusu\n\nYurt başvuruları e-Devlet kapısı üzerinden Ağustos ayında alınır.\n",
        encoding="utf-8",
    )

    cfg = tmp_path / "kasif.toml"
    db = tmp_path / "index.db"
    cfg.write_text(
        f'[index]\nfolders = []\ndb = "{db.as_posix()}"\n',
        encoding="utf-8",
    )

    fake_bins = {"claude": "C:/bin/claude.exe", "agy": "C:/bin/agy.exe", "codex": None}
    registry = ProviderRegistry(which_fn=lambda n: fake_bins.get(n))
    app = create_api_app(cfg, registry=registry, embedder=FakeEmbedder(dim=128))

    with TestClient(app) as client:
        # 1. Health & Providers
        health = client.get("/api/health")
        assert health.status_code == 200
        assert health.json()["status"] == "ok"
        assert health.json()["version"] == "0.2.1"

        provs = client.get("/api/providers").json()
        by_id = {p["id"]: p for p in provs["providers"]}
        assert by_id["claude"]["available"] is True
        assert by_id["codex"]["available"] is False

        # 2. Settings GET/PUT (default 0.45 / strict_rag False / local_thinking_enabled False)
        s0 = client.get("/api/settings").json()
        assert s0["rag_min_score"] == 0.45
        assert s0["strict_rag"] is False
        assert s0["local_thinking_enabled"] is False

        s1 = client.put(
            "/api/settings",
            json={
                "rag_min_score": 0.40,
                "strict_rag": True,
                "compare_bilge_tokens": True,
                "openai_model": "qwen2.5:7b",
                "local_thinking_enabled": True,
            },
        ).json()
        assert s1["rag_min_score"] == 0.40
        assert s1["strict_rag"] is True
        assert s1["compare_bilge_tokens"] is True
        assert s1["openai_model"] == "qwen2.5:7b"
        assert s1["local_thinking_enabled"] is True

        # 3. Sources add -> reindex SSE -> delete
        added = client.post("/api/sources", json={"path": str(docs_dir)}).json()
        assert added["added"] is True
        assert len(added["folders"]) == 1

        reindex_resp = client.post("/api/reindex")
        assert reindex_resp.status_code == 200
        events = _parse_sse(reindex_resp.text)
        event_names = [name for name, _ in events]
        assert "progress" in event_names
        assert "done" in event_names
        done_payload = next(p for n, p in events if n == "done")
        assert done_payload["file_count"] == 1
        assert done_payload["chunk_count"] >= 1

        removed = client.request("DELETE", "/api/sources", json={"path": str(docs_dir)}).json()
        assert removed["removed"] is True
        assert removed["folders"] == []


def test_api_chats_streaming_tokens_strict_rag_and_open_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    docs_dir = tmp_path / "arsiv"
    docs_dir.mkdir()
    doc1 = docs_dir / "yurt.md"
    doc1.write_text(
        "# Yurt Başvuru\n\nKYK yurt başvurusu e-Devlet kapısından çevrimiçi yapılır.\n",
        encoding="utf-8",
    )
    doc2 = docs_dir / "uzun_burs.md"
    doc2.write_text(
        "# Burs Yönetmeliği\n\n" + ("Burs değerlendirme ölçütleri ek maddelerde sıralanır. " * 40),
        encoding="utf-8",
    )

    cfg = tmp_path / "kasif.toml"
    db = tmp_path / "index.db"
    cfg.write_text(
        f'[index]\nfolders = ["{docs_dir.as_posix()}"]\ndb = "{db.as_posix()}"\n',
        encoding="utf-8",
    )

    fake_provider = _StreamingFakeProvider(["KYK yurt başvurusu ", "e-Devlet üzerinden yapılır."])
    registry = ProviderRegistry(which_fn=lambda n: "claude" if n == "claude" else None)
    registry._providers["claude"] = fake_provider

    app = create_api_app(cfg, registry=registry, embedder=FakeEmbedder(dim=128))
    with TestClient(app) as client:
        # Önce indeksle
        assert client.post("/api/reindex").status_code == 200

        # Eşiği düşür ki FakeEmbedder ile kesin eşleşme gelsin, karşılaştırmayı aç
        client.put(
            "/api/settings",
            json={
                "rag_min_score": 0.10,
                "rag_dynamic": True,
                "compare_bilge_tokens": True,
                "strict_rag": False,
            },
        )

        # Sohbet oluştur ve streaming mesaj gönder
        chat = client.post("/api/chats", json={"provider_id": "claude"}).json()
        chat_id = chat["id"]

        msg_resp = client.post(
            f"/api/chats/{chat_id}/messages",
            json={"content": "KYK yurt başvurusu nasıl yapılır?", "provider_id": "claude"},
        )
        assert msg_resp.status_code == 200
        events = _parse_sse(msg_resp.text)
        deltas = [p["text"] for n, p in events if n == "delta"]
        assert "".join(deltas) == "KYK yurt başvurusu e-Devlet üzerinden yapılır."

        done = next(p for n, p in events if n == "done")
        assert done["content"] == "KYK yurt başvurusu e-Devlet üzerinden yapılır."
        assert len(done["sources"]) >= 1
        assert "w-bilge:" in done["usage_display"]
        assert "wo-bilge:" in done["usage_display"]
        assert len(fake_provider.calls) == 1

        # Sohbet geçmişi ve başlık güncellemesi doğrulansın
        detail = client.get(f"/api/chats/{chat_id}").json()
        assert detail["chat"]["title"].startswith("KYK yurt başvurusu")
        assert len(detail["messages"]) == 2

        # Katı RAG + yüksek eşik (0.95): 0 parça -> model çağrısı yapmadan kısa devre!
        client.put("/api/settings", json={"rag_min_score": 0.95, "strict_rag": True})
        strict_resp = client.post(
            f"/api/chats/{chat_id}/messages",
            json={"content": "Mars koloni yönetmeliği nedir?", "provider_id": "claude"},
        )
        strict_events = _parse_sse(strict_resp.text)
        strict_done = next(p for n, p in strict_events if n == "done")
        assert strict_done["content"] == STRICT_RAG_NOT_FOUND_MESSAGE
        assert strict_done["usage"]["with_bilge"]["total_tokens"] == 0
        # Model yeniden çağrılmadı
        assert len(fake_provider.calls) == 1

        # /api/open-file (hem ham yol hem file:/// URI)
        opened: list[str] = []
        if sys.platform == "win32":
            monkeypatch.setattr(os, "startfile", lambda p: opened.append(p))
        else:
            monkeypatch.setattr("kasif.api.subprocess.Popen", lambda cmd: opened.append(cmd[-1]))

        open_resp = client.post("/api/open-file", json={"path": doc1.as_uri()})
        assert open_resp.status_code == 200
        assert Path(opened[0]).resolve() == doc1.resolve()

        assert client.post("/api/open-file", json={"path": str(tmp_path / "yok.md")}).status_code == 404

        # Sohbeti sil
        assert client.delete(f"/api/chats/{chat_id}").status_code == 200
        assert client.get(f"/api/chats/{chat_id}").status_code == 404


def test_api_excludes_reasoning_only_fallback_from_next_turn_history(
    tmp_path: Path,
) -> None:
    from kasif.providers.openai_compat import _format_reasoning_only_fallback

    cfg = tmp_path / "kasif.toml"
    db = tmp_path / "index.db"
    cfg.write_text(
        f'[index]\nfolders = []\ndb = "{db.as_posix()}"\n',
        encoding="utf-8",
    )

    fallback_text = _format_reasoning_only_fallback("Yarım kalan ham reasoning metni")
    responses = [[fallback_text], ["Temiz ikinci yanıt."]]

    class _TurnProvider(BaseProvider):
        def __init__(self) -> None:
            self.calls: list[ProviderRequest] = []

        def info(self) -> ProviderInfo:
            return ProviderInfo(
                id="openai_compat",
                label="Yerel / OpenAI API",
                kind="api",
                available=True,
                default_model="qwen3.5:4b",
                models=("qwen3.5:4b",),
            )

        def stream(self, request: ProviderRequest, *, cancel_event=None):
            self.calls.append(request)
            idx = len(self.calls) - 1
            for piece in responses[idx]:
                yield piece

    turn_provider = _TurnProvider()
    registry = ProviderRegistry(which_fn=lambda _: None)
    registry._providers["openai_compat"] = turn_provider

    app = create_api_app(cfg, registry=registry, embedder=FakeEmbedder(dim=128))
    with TestClient(app) as client:
        chat = client.post("/api/chats", json={"provider_id": "openai_compat"}).json()
        chat_id = chat["id"]

        # 1. Tur: reasoning-only fallback ekrana/DB'ye yazılır
        resp1 = client.post(
            f"/api/chats/{chat_id}/messages",
            json={"content": "İlk soru", "provider_id": "openai_compat"},
        )
        assert resp1.status_code == 200
        done1 = next(p for n, p in _parse_sse(resp1.text) if n == "done")
        assert "Yarım kalan ham reasoning metni" in done1["content"]

        # 2. Tur: modele giden geçmişte reasoning-only uyarı notu ve ham reasoning olmamalı
        resp2 = client.post(
            f"/api/chats/{chat_id}/messages",
            json={"content": "İkinci soru", "provider_id": "openai_compat"},
        )
        assert resp2.status_code == 200
        done2 = next(p for n, p in _parse_sse(resp2.text) if n == "done")
        assert done2["content"] == "Temiz ikinci yanıt."

        assert len(turn_provider.calls) == 2
        second_turn_messages = turn_provider.calls[1].messages
        assert all(
            "Yarım kalan ham reasoning metni" not in m.content
            and "yalnızca düşünme" not in m.content
            for m in second_turn_messages
        )
        assert [m.content for m in second_turn_messages] == ["İlk soru", "İkinci soru"]
