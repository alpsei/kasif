"""Sağlayıcı (CLI + OpenAI uyumlu API) ve sohbet deposu (chat.db) testleri."""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
import threading
from typing import Any

import httpx
import pytest

from kasif.chat_store import (
    ChatSettings,
    ChatStore,
    load_chat_settings,
    make_session_title,
    save_chat_settings,
)
from kasif.chunkers.belge import TextChunk
from kasif.embed import FakeEmbedder
from kasif.providers.base import (
    STRICT_RAG_NOT_FOUND_MESSAGE,
    ChatMessage,
    MessageTokenMetrics,
    ProviderError,
    ProviderRequest,
    SourceReference,
    TokenUsage,
    build_system_prompt,
    filter_conversation_history,
    format_conversation_prompt,
    is_reasoning_only_fallback,
    select_rag_sources,
)
from kasif.providers.cli import AgyCLIProvider, ClaudeCLIProvider, CodexCLIProvider
from kasif.providers.openai_compat import (
    DEFAULT_LOCAL_MIN_MAX_TOKENS,
    OpenAICompatConfig,
    OpenAICompatProvider,
    _format_reasoning_only_fallback,
    _is_local_base_url,
    _should_trust_env,
    fetch_openai_models,
)
from kasif.providers.registry import ProviderRegistry
from kasif.providers.tokens import (
    LocalTokenCounter,
    compute_payload_token_metrics,
    count_tokens,
)
from kasif.store import IndexStore


def test_registry_detects_available_and_missing_cli_providers() -> None:
    fake_bins = {
        "claude": "/usr/local/bin/claude",
        "agy": "/usr/local/bin/agy",
        "codex": None,
    }
    registry = ProviderRegistry(which_fn=lambda name: fake_bins.get(name))
    infos = {info.id: info for info in registry.list_infos()}

    assert infos["claude"].available is True
    assert infos["agy"].available is True
    assert infos["codex"].available is False
    assert "codex" in infos["codex"].unavailable_reason
    assert infos["openai_compat"].available is True
    assert registry.first_available_id() == "claude"


def test_cli_providers_build_expected_commands_and_parse_streams() -> None:
    claude = ClaudeCLIProvider(which_fn=lambda _: "claude")
    claude_cmd = claude.build_command("claude", "sonnet")
    assert claude_cmd[:6] == [
        "claude",
        "-p",
        "--output-format",
        "stream-json",
        "--verbose",
        "--include-partial-messages",
    ]
    assert "--strict-mcp-config" in claude_cmd
    assert "--mcp-config" in claude_cmd
    mcp_cfg_path = Path(claude_cmd[claude_cmd.index("--mcp-config") + 1])
    assert json.loads(mcp_cfg_path.read_text(encoding="utf-8")) == {"mcpServers": {}}
    assert "--tools" in claude_cmd and claude_cmd[claude_cmd.index("--tools") + 1] == ""
    assert "--disable-slash-commands" in claude_cmd
    assert "--no-session-persistence" in claude_cmd
    assert claude_cmd[-2:] == ["--model", "sonnet"]

    state: dict[str, Any] = {
        "saw_deltas": False,
        "emitted_text": "",
        "error": None,
        "usage": None,
    }
    delta_line = json.dumps(
        {
            "type": "stream_event",
            "event": {
                "type": "content_block_delta",
                "delta": {"type": "text_delta", "text": "Merhaba "},
            },
        }
    )
    out1 = claude.parse_output_line(delta_line, state)
    assert out1 == "Merhaba "
    state["emitted_text"] += out1

    # Kısmi delta geldiyse sonraki tam assistant mesajını tekrarlamamalı
    dup_line = json.dumps(
        {
            "type": "assistant",
            "message": {"content": [{"type": "text", "text": "Merhaba dünya"}]},
        }
    )
    assert claude.parse_output_line(dup_line, state) == ""

    # Claude result satırından token kullanımı yakalanmalı
    claude_result = json.dumps(
        {
            "type": "result",
            "is_error": False,
            "result": "Merhaba dünya",
            "usage": {"input_tokens": 300, "cache_read_input_tokens": 100, "output_tokens": 50},
        }
    )
    assert claude.parse_output_line(claude_result, state) == ""
    assert state["usage"] == TokenUsage(input_tokens=400, output_tokens=50, total_tokens=450)

    agy = AgyCLIProvider(which_fn=lambda _: "agy")
    assert agy.pass_prompt_via_stdin is False
    assert agy.build_command("agy", "", "Merhaba") == [
        "agy",
        "--no-server",
        "--disable-slash-commands",
        "--new-project",
        "--output-format",
        "stream-json",
        "-p=Merhaba",
    ]
    assert agy.build_command("agy", "pro", "Soru") == [
        "agy",
        "--no-server",
        "--disable-slash-commands",
        "--new-project",
        "--output-format",
        "stream-json",
        "--model",
        "pro",
        "-p=Soru",
    ]
    agy_state: dict[str, Any] = {
        "saw_deltas": False,
        "emitted_text": "",
        "error": None,
        "usage": None,
    }
    assert agy.parse_output_line("Düz metin satırı\n", agy_state) == "Düz metin satırı\n"

    codex = CodexCLIProvider(which_fn=lambda _: None)
    assert codex.info().available is False
    codex_cmd = codex.build_command("codex", "")
    assert "mcp_servers.kasif.enabled=false" in codex_cmd
    with pytest.raises(ProviderError):
        list(
            codex.stream(
                ProviderRequest(messages=[ChatMessage(role="user", content="Test")])
            )
        )


def test_agy_cli_parses_real_stream_json_events_and_token_usage() -> None:
    agy = AgyCLIProvider(which_fn=lambda _: "agy")

    # 1. Akışta agent_response text_delta geldiğinde result.response tekrarlanmamalı, usage yakalanmalı
    state: dict[str, Any] = {
        "saw_deltas": False,
        "emitted_text": "",
        "error": None,
        "usage": None,
    }
    lines = [
        json.dumps({"event": "init", "session_id": "abc-123"}),
        json.dumps(
            {
                "event": "step_update",
                "step_update": {
                    "step_index": 0,
                    "state": "DONE",
                    "step_type": "user_input",
                    "text_delta": "kullanici sorusu",
                },
            }
        ),
        json.dumps(
            {
                "event": "step_update",
                "step_update": {
                    "step_index": 1,
                    "state": "RUNNING",
                    "step_type": "agent_response",
                    "text_delta": "test ",
                },
            }
        ),
        json.dumps(
            {
                "event": "step_update",
                "step_update": {
                    "step_index": 1,
                    "state": "DONE",
                    "step_type": "agent_response",
                    "text_delta": "basarili\n",
                },
            }
        ),
        json.dumps(
            {
                "event": "result",
                "result": {
                    "status": "SUCCESS",
                    "response": "test basarili\n",
                    "usage": {
                        "input_tokens": 900,
                        "output_tokens": 340,
                        "total_tokens": 1240,
                    },
                },
            }
        ),
    ]

    emitted: list[str] = []
    for line in lines:
        chunk = agy.parse_output_line(line + "\n", state)
        if chunk:
            state["emitted_text"] += chunk
            emitted.append(chunk)

    assert emitted == ["test ", "basarili\n"]
    assert "".join(emitted) == "test basarili\n"
    assert state["error"] is None
    assert state["usage"] == TokenUsage(input_tokens=900, output_tokens=340, total_tokens=1240)

    # 2. total_tokens yoksa input + output toplanmalı ve delta yokken result.response dönmeli
    fallback_state: dict[str, Any] = {
        "saw_deltas": False,
        "emitted_text": "",
        "error": None,
        "usage": None,
    }
    assert (
        agy.parse_output_line(json.dumps({"event": "init"}) + "\n", fallback_state)
        == ""
    )
    fallback_out = agy.parse_output_line(
        json.dumps(
            {
                "event": "result",
                "result": {
                    "status": "SUCCESS",
                    "response": "test basarili\n",
                    "usage": {"input_tokens": 500, "output_tokens": 120},
                },
            }
        )
        + "\n",
        fallback_state,
    )
    assert fallback_out == "test basarili\n"
    assert fallback_state["usage"] is not None
    assert fallback_state["usage"].effective_total == 620


def test_dynamic_rag_selection_and_token_metrics_display() -> None:
    c1 = SourceReference("a.pdf", 1, 1, "belge", 0.82, "Yüksek alakalı")
    c2 = SourceReference("b.pdf", 2, 2, "belge", 0.48, "Yeni eşik üstü (0.45)")
    c3 = SourceReference("c.pdf", 3, 3, "belge", 0.41, "Alakasız")

    # Varsayılan dinamik eşik 0.45: 0.48 geçer, 0.41 elenir
    dynamic_hits = select_rag_sources([c1, c2, c3], dynamic=True)
    assert [h.path for h in dynamic_hits] == ["a.pdf", "b.pdf"]

    # Katı eşik testi
    strict_hits = select_rag_sources([c1, c2, c3], dynamic=True, min_score=0.55)
    assert [h.path for h in strict_hits] == ["a.pdf"]

    fixed_hits = select_rag_sources([c1, c2, c3], dynamic=False)
    assert [h.path for h in fixed_hits] == ["a.pdf", "b.pdf", "c.pdf"]

    # Esnek vs Katı RAG sistem yönergesi
    flex_prompt = build_system_prompt(has_rag=True, strict_rag=False)
    assert STRICT_RAG_NOT_FOUND_MESSAGE not in flex_prompt

    strict_prompt = build_system_prompt(has_rag=True, strict_rag=True)
    assert "Yalnızca aşağıda verilen yerel belge parçalarındaki bilgileri kullan." in strict_prompt
    assert STRICT_RAG_NOT_FOUND_MESSAGE in strict_prompt

    single = MessageTokenMetrics(with_bilge=TokenUsage(total_tokens=380), compare_enabled=False)
    assert single.format_display() == "w-bilge: 380 token"

    empty_single = MessageTokenMetrics(with_bilge=None, compare_enabled=False)
    assert empty_single.format_display() == "w-bilge: —"

    both = MessageTokenMetrics(
        with_bilge=TokenUsage(total_tokens=380),
        without_bilge=TokenUsage(total_tokens=4920),
        compare_enabled=True,
    )
    assert both.format_display() == "w-bilge: 380 token  |  wo-bilge: 4920 token (%92 tasarruf)"


def test_local_payload_token_counter_and_index_corpus_comparison(tmp_path: Path) -> None:
    class _FakeBilgeTokenizer:
        def encode(self, text: str, *, add_special_tokens: bool = True) -> list[int]:
            assert add_special_tokens is False
            return [idx for idx, _ in enumerate(text.split())]

    # 1. Bilge tokenizer ve len/4 yedeği
    fake_tok = _FakeBilgeTokenizer()
    assert count_tokens("KYK yurt başvuru şartları", tokenizer=fake_tok) == 4
    assert count_tokens("12345678", tokenizer=None) == 2
    assert count_tokens("", tokenizer=None) == 0

    # 2. index.db tüm korpus metni üzerinden anlık w-bilge vs wo-bilge hesabı
    db_path = tmp_path / "index.db"
    embedder = FakeEmbedder(dim=64)
    chunks = [
        TextChunk(1, 5, " ".join(["yurt"] * 20)),
        TextChunk(6, 15, " ".join(["burs"] * 200)),
        TextChunk(16, 30, " ".join(["disiplin"] * 250)),
    ]
    with IndexStore(db_path) as store:
        store.upsert_file(
            path="yonetmelik.pdf",
            file_hash="h1",
            mtime=1.0,
            tur="belge",
            chunks=chunks,
            vectors=embedder.encode_document([c.text for c in chunks]),
        )
        counter = LocalTokenCounter(tokenizer=fake_tok)
        corpus_tokens = counter.count_corpus_tokens(
            db_path=db_path,
            chunk_count=store.count_chunks(),
            chunk_texts_loader=store.get_all_chunk_texts,
        )
        assert corpus_tokens == 470

    selected = [
        SourceReference(
            path="yonetmelik.pdf",
            start_line=1,
            end_line=5,
            tur="belge",
            score=0.9,
            snippet=chunks[0].text,
        )
    ]
    metrics = compute_payload_token_metrics(
        question="Yurt şartı nedir?",
        selected_sources=selected,
        answer="Yurt başvurusu çevrimiçi yapılır.",
        compare_enabled=True,
        corpus_tokens=corpus_tokens,
        tokenizer=fake_tok,
    )
    assert metrics.with_bilge is not None
    assert metrics.without_bilge is not None
    assert metrics.with_bilge.effective_total < metrics.without_bilge.effective_total
    assert "tasarruf)" in metrics.format_display()


def test_format_conversation_prompt_includes_rag_sources_and_history() -> None:
    src = SourceReference(
        path="C:/belgeler/kyk.pdf",
        start_line=4,
        end_line=5,
        tur="belge",
        score=0.87,
        snippet="Yurt başvuruları Ağustos ayında yapılır.",
    )
    assert src.location_label == "Sayfa 4–5"

    req = ProviderRequest(
        messages=[
            ChatMessage(role="user", content="İlk soru"),
            ChatMessage(role="assistant", content="İlk yanıt"),
            ChatMessage(role="user", content="Başvurular ne zaman?"),
        ],
        sources=[src],
    )
    prompt = format_conversation_prompt(req)
    assert "kyk.pdf" in prompt
    assert "Sayfa 4–5" in prompt
    assert "Yurt başvuruları Ağustos ayında yapılır." in prompt
    assert "İlk soru" in prompt
    assert "Başvurular ne zaman?" in prompt


def test_openai_compat_provider_streams_sse_injects_rag_and_lists_models() -> None:
    captured: dict[str, Any] = {}

    class _MockOpenAIHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_GET(self) -> None:
            if self.path == "/v1/models":
                body = json.dumps(
                    {"data": [{"id": "qwen2.5:7b"}, {"id": "llama3.2"}]}
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(404)
            self.end_headers()

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length).decode("utf-8")
            captured["auth"] = self.headers.get("Authorization")
            captured["body"] = json.loads(raw)

            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            chunks = ["KYK ", "başvuruları ", "Ağustos'tadır."]
            for part in chunks:
                line = f"data: {json.dumps({'choices': [{'delta': {'content': part}}]})}\n\n"
                self.wfile.write(line.encode("utf-8"))
                self.wfile.flush()
            usage_line = f"data: {json.dumps({'choices': [], 'usage': {'prompt_tokens': 210, 'completion_tokens': 45, 'total_tokens': 255}})}\n\n"
            self.wfile.write(usage_line.encode("utf-8"))
            self.wfile.flush()
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

    server = HTTPServer(("127.0.0.1", 0), _MockOpenAIHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        base_url = f"http://127.0.0.1:{port}/v1"
        models = fetch_openai_models(base_url, api_key="test-key")
        assert models == ["llama3.2", "qwen2.5:7b"]

        provider = OpenAICompatProvider(
            OpenAICompatConfig(
                base_url=base_url,
                model="qwen2.5:7b",
                api_key="gizli-anahtar",
            )
        )
        src = SourceReference(
            path="C:/belgeler/duyuru.pdf",
            start_line=2,
            end_line=2,
            tur="belge",
            score=0.91,
            snippet="Başvurular Ağustos ayında alınacaktır.",
        )
        req = ProviderRequest(
            messages=[ChatMessage(role="user", content="Başvurular ne zaman?")],
            sources=[src],
        )

        streamed = list(provider.stream(req))
        assert "".join(streamed) == "KYK başvuruları Ağustos'tadır."
        assert req.usage == TokenUsage(input_tokens=210, output_tokens=45, total_tokens=255)
        assert captured["auth"] == "Bearer gizli-anahtar"
        assert captured["body"]["model"] == "qwen2.5:7b"
        assert captured["body"]["stream"] is True
        system_msg = captured["body"]["messages"][0]["content"]
        assert "duyuru.pdf" in system_msg
        assert "Başvurular Ağustos ayında alınacaktır." in system_msg
    finally:
        server.shutdown()
        server.server_close()


def test_chat_store_and_settings_roundtrip(tmp_path: Path) -> None:
    # Varsayılanlar: rag_min_score=0.45, strict_rag=False, local_thinking_enabled=False
    defaults = ChatSettings()
    assert defaults.rag_min_score == 0.45
    assert defaults.strict_rag is False
    assert defaults.local_thinking_enabled is False
    assert defaults.openai_config().thinking_enabled is False
    assert defaults.openai_config().timeout >= 300.0

    # Eski JSON dosyasında alanlar yoksa yeni varsayılanlar (0.45 / False) gelmeli
    legacy_file = tmp_path / "legacy_settings.json"
    legacy_file.write_text('{"active_provider": "agy"}\n', encoding="utf-8")
    legacy_loaded = load_chat_settings(legacy_file)
    assert legacy_loaded.rag_min_score == 0.45
    assert legacy_loaded.strict_rag is False
    assert legacy_loaded.local_thinking_enabled is False

    settings_file = tmp_path / "chat_settings.json"
    saved = ChatSettings(
        active_provider="openai_compat",
        cli_models={"claude": "sonnet"},
        openai_base_url="http://localhost:1234/v1",
        openai_model="qwen2.5",
        openai_api_key="sk-test",
        rag_top_k=10,
        rag_dynamic=True,
        rag_min_score=0.45,
        rag_for_cli=False,
        strict_rag=True,
        compare_bilge_tokens=True,
        local_thinking_enabled=True,
    )
    save_chat_settings(saved, settings_file)
    loaded = load_chat_settings(settings_file)
    assert loaded.active_provider == "openai_compat"
    assert loaded.cli_models == {"claude": "sonnet"}
    assert loaded.openai_base_url == "http://localhost:1234/v1"
    assert loaded.openai_model == "qwen2.5"
    assert loaded.openai_api_key == "sk-test"
    assert loaded.rag_top_k == 10
    assert loaded.rag_dynamic is True
    assert loaded.rag_min_score == 0.45
    assert loaded.rag_for_cli is False
    assert loaded.strict_rag is True
    assert loaded.compare_bilge_tokens is True
    assert loaded.local_thinking_enabled is True
    assert loaded.openai_config().thinking_enabled is True

    assert make_session_title("   KYK yurt   başvuru şartları nelerdir? ") == (
        "KYK yurt başvuru şartları nelerdir?"
    )

    chat_db = tmp_path / "chat.db"
    src = SourceReference(
        path="C:/belgeler/not.md",
        start_line=1,
        end_line=12,
        tur="belge",
        score=0.82,
        snippet="Örnek içerik",
    )
    with ChatStore(chat_db) as store:
        session = store.create_session("Yurt sorusu", provider_id="claude", model="sonnet")
        store.add_message(session.id, "user", "Yurt başvurusu nasıl?")
        initial_metrics = MessageTokenMetrics(
            with_bilge=TokenUsage(input_tokens=300, output_tokens=80, total_tokens=380),
            without_bilge=TokenUsage(input_tokens=4840, output_tokens=80, total_tokens=4920),
            compare_enabled=True,
        )
        store.add_message(
            session.id,
            "assistant",
            "E-Devlet üzerinden yapılır.",
            sources=[src],
            usage=initial_metrics,
        )

        sessions = store.list_sessions()
        assert len(sessions) == 1
        assert sessions[0].title == "Yurt sorusu"

        messages = store.get_messages(session.id)
        assert len(messages) == 2
        assert messages[1].sources[0].filename == "not.md"
        assert messages[1].sources[0].location_label == "Satır 1–12"
        assert messages[1].usage == initial_metrics
        assert (
            messages[1].usage.format_display()
            == "w-bilge: 380 token  |  wo-bilge: 4920 token (%92 tasarruf)"
        )

        assert store.delete_session(session.id) is True
        assert store.list_sessions() == []
        assert store.get_messages(session.id) == []


def test_openai_compat_thinking_mode_think_stripping_and_reasoning_fallback() -> None:
    recorded_bodies: list[dict[str, Any]] = []
    scenario = {"mode": "strip_think"}

    class _ThinkingMockHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            recorded_bodies.append(body)

            if scenario["mode"] == "reject_think_once" and "think" in body:
                self.send_response(400)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(b'{"error": {"message": "unknown field think"}}')
                return

            if scenario["mode"] == "reject_reasoning_effort" and "reasoning_effort" in body:
                self.send_response(422)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(
                    b'{"error": {"message": "unsupported reasoning_effort value"}}'
                )
                return

            if scenario["mode"] == "reject_both_thinking_params" and (
                "think" in body or "reasoning_effort" in body
            ):
                self.send_response(400)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(b'{"error": {"message": "invalid parameter"}}')
                return

            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()

            if scenario["mode"] == "strip_think":
                # Parçalanmış <think>...</think> etiketi akıştan temizlenmeli
                deltas = [
                    {"content": "<thi"},
                    {"content": "nk>gizli akıl yürütme"},
                    {"content": "</th"},
                    {"content": "ink>\n\nEXTI kesmesi 16 hattan oluşur."},
                ]
            elif scenario["mode"] == "reasoning_only":
                # content boş ama reasoning dolu gelirse boş baloncuk yerine uyarı + özet dönmeli
                deltas = [
                    {"content": "", "reasoning": "Kullanıcı 6 parçalı PDF bağlamını soruyor. "},
                    {"content": "", "reasoning_content": "EXTI_PR kesme bayrağını temizler."},
                ]
            else:
                deltas = [{"content": "Başarılı yanıt."}]

            for d in deltas:
                self.wfile.write(
                    f"data: {json.dumps({'choices': [{'delta': d}]})}\n\n".encode("utf-8")
                )
                self.wfile.flush()
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

    server = HTTPServer(("127.0.0.1", 0), _ThinkingMockHandler)
    port = server.server_address[1]
    threading.Thread(target=server.serve_forever, daemon=True).start()

    try:
        base_url = f"http://127.0.0.1:{port}/v1"
        rag_sources = [
            SourceReference(
                path=f"C:/belgeler/sayfa_{i}.pdf",
                start_line=i,
                end_line=i,
                tur="belge",
                score=0.7,
                snippet=f"Gömülü sistemler kesme parçası {i}.",
            )
            for i in range(1, 7)
        ]

        # 1. Düşünme kapalı (varsayılan) + Qwen3.5:
        # think=False, reasoning_effort="none", max_tokens>=2048, /no_think ekli, <think> temizlenir
        provider_off = OpenAICompatProvider(
            OpenAICompatConfig(
                base_url=base_url,
                model="qwen3.5:4b",
                thinking_enabled=False,
            )
        )
        req1 = ProviderRequest(
            messages=[ChatMessage(role="user", content="EXTI kesmesi nedir?")],
            sources=rag_sources,
        )
        out1 = "".join(provider_off.stream(req1))
        assert out1 == "EXTI kesmesi 16 hattan oluşur."
        assert recorded_bodies[-1]["think"] is False
        assert recorded_bodies[-1]["reasoning_effort"] == "none"
        assert recorded_bodies[-1]["max_tokens"] >= DEFAULT_LOCAL_MIN_MAX_TOKENS
        assert "/no_think" in recorded_bodies[-1]["messages"][-1]["content"]

        # 1b. Yerel modelde küçük max_tokens verilse bile en az 2048'e yükseltilir; büyükse korunur
        scenario["mode"] = "plain"
        provider_small_max = OpenAICompatProvider(
            OpenAICompatConfig(
                base_url=base_url,
                model="qwen3.5:4b",
                thinking_enabled=False,
                max_tokens=512,
            )
        )
        assert "".join(provider_small_max.stream(req1)) == "Başarılı yanıt."
        assert recorded_bodies[-1]["max_tokens"] == 2048

        provider_large_max = OpenAICompatProvider(
            OpenAICompatConfig(
                base_url=base_url,
                model="qwen3.5:4b",
                thinking_enabled=False,
                max_tokens=4096,
            )
        )
        assert "".join(provider_large_max.stream(req1)) == "Başarılı yanıt."
        assert recorded_bodies[-1]["max_tokens"] == 4096

        # 2. content boş ama reasoning doluysa boş yanıt yerine anlamlı Türkçe yedek döner
        scenario["mode"] = "reasoning_only"
        out2 = "".join(provider_off.stream(req1))
        assert out2.strip() != ""
        assert "reasoning" in out2.lower()
        assert "EXTI_PR" in out2
        assert is_reasoning_only_fallback(out2) is True

        # 3. Düşünme açıkken think=True gider, reasoning_effort="none" ve /no_think eklenmez
        scenario["mode"] = "plain"
        provider_on = OpenAICompatProvider(
            OpenAICompatConfig(
                base_url=base_url,
                model="qwen3.5:4b",
                thinking_enabled=True,
            )
        )
        out3 = "".join(provider_on.stream(req1))
        assert out3 == "Başarılı yanıt."
        assert recorded_bodies[-1]["think"] is True
        assert "reasoning_effort" not in recorded_bodies[-1]
        assert recorded_bodies[-1]["max_tokens"] >= 2048
        assert "/no_think" not in recorded_bodies[-1]["messages"][-1]["content"]

        # 4. Sunucu `think` alanını 400 ile reddederse `think`'i düşürüp `reasoning_effort` ile devam eder
        scenario["mode"] = "reject_think_once"
        out4 = "".join(provider_off.stream(req1))
        assert out4 == "Başarılı yanıt."
        assert "think" not in recorded_bodies[-1]
        assert recorded_bodies[-1]["reasoning_effort"] == "none"

        # 5. Sunucu `reasoning_effort` alanını 422 ile reddederse `think=False` ile devam eder
        scenario["mode"] = "reject_reasoning_effort"
        out5 = "".join(provider_off.stream(req1))
        assert out5 == "Başarılı yanıt."
        assert "reasoning_effort" not in recorded_bodies[-1]
        assert recorded_bodies[-1]["think"] is False

        # 6. Sunucu her iki düşünme parametresini de reddederse hatasız saf isteğe düşer
        scenario["mode"] = "reject_both_thinking_params"
        out6 = "".join(provider_off.stream(req1))
        assert out6 == "Başarılı yanıt."
        assert "think" not in recorded_bodies[-1]
        assert "reasoning_effort" not in recorded_bodies[-1]
    finally:
        server.shutdown()
        server.server_close()


def test_openai_compat_bypasses_system_proxy_for_local_urls_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Yerel loopback adreslerde trust_env=False, uzak sunucularda trust_env=True olmalı
    assert _is_local_base_url("http://localhost:11434/v1") is True
    assert _is_local_base_url("http://LOCALHOST:1234/v1") is True
    assert _is_local_base_url("http://127.0.0.1:11434/v1") is True
    assert _is_local_base_url("http://[::1]:11434/v1") is True
    assert _should_trust_env("http://localhost:11434/v1") is False
    assert _should_trust_env("http://127.0.0.1:11434/v1") is False
    assert _should_trust_env("http://[::1]:11434/v1") is False

    assert _is_local_base_url("https://api.openai.com/v1") is False
    assert _is_local_base_url("http://192.168.1.50:11434/v1") is False
    assert _should_trust_env("https://api.openai.com/v1") is True
    assert _should_trust_env("http://192.168.1.50:11434/v1") is True

    # Geçersiz/ulaşılamaz proxy ortam değişkenleri varken yerel /models ve /chat/completions çalışmalı
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:1")
    monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:1")
    monkeypatch.setenv("ALL_PROXY", "http://127.0.0.1:1")

    seen_trust_env: list[bool] = []
    real_client_cls = httpx.Client

    class _SpyClient(real_client_cls):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            seen_trust_env.append(bool(kwargs.get("trust_env", True)))
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(httpx, "Client", _SpyClient)

    class _LocalProxyTestHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_GET(self) -> None:
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps({"data": [{"id": "qwen3.5:4b"}]}).encode("utf-8"))

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(length)
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(
                json.dumps(
                    {"choices": [{"message": {"content": "Proxy atlandı."}}]}
                ).encode("utf-8")
            )

    server = HTTPServer(("127.0.0.1", 0), _LocalProxyTestHandler)
    port = server.server_address[1]
    threading.Thread(target=server.serve_forever, daemon=True).start()

    try:
        base_url = f"http://127.0.0.1:{port}/v1"
        models = fetch_openai_models(base_url)
        assert models == ["qwen3.5:4b"]

        provider = OpenAICompatProvider(
            OpenAICompatConfig(base_url=base_url, model="qwen3.5:4b")
        )
        req = ProviderRequest(messages=[ChatMessage(role="user", content="Merhaba")])
        assert "".join(provider.stream(req)) == "Proxy atlandı."
        assert seen_trust_env == [False, False]
    finally:
        server.shutdown()
        server.server_close()

    # Uzak URL için trust_env=True geçildiğini doğrula (gerçek ağa çıkmadan mock taşıma ile)
    remote_trust_env: list[bool] = []

    class _RemoteMockClient:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            remote_trust_env.append(bool(kwargs.get("trust_env", True)))

        def __enter__(self) -> _RemoteMockClient:
            return self

        def __exit__(self, *_: object) -> None:
            return None

        def get(self, url: str, headers: dict[str, str] | None = None) -> httpx.Response:
            return httpx.Response(200, json={"data": [{"id": "gpt-4o-mini"}]})

    monkeypatch.setattr(httpx, "Client", _RemoteMockClient)
    assert fetch_openai_models("https://api.openai.com/v1", api_key="sk-test") == [
        "gpt-4o-mini"
    ]
    assert remote_trust_env == [True]


def test_reasoning_only_fallback_is_filtered_from_subsequent_history() -> None:
    fallback_msg = _format_reasoning_only_fallback("Ham yarım kalan reasoning düşüncesi...")
    assert is_reasoning_only_fallback(fallback_msg) is True
    assert is_reasoning_only_fallback("Normal asistan yanıtı.") is False

    raw_history = [
        ChatMessage(role="user", content="İlk soru"),
        ChatMessage(role="assistant", content="İlk doğru yanıt."),
        ChatMessage(role="user", content="İkinci soru"),
        ChatMessage(role="assistant", content=fallback_msg),
        ChatMessage(role="user", content="Üçüncü soru"),
    ]
    filtered = filter_conversation_history(raw_history)
    assert [m.content for m in filtered] == [
        "İlk soru",
        "İlk doğru yanıt.",
        "İkinci soru",
        "Üçüncü soru",
    ]

    # OpenAI uyumlu API mesaj inşasında reasoning-only uyarı notu ve ham reasoning gitmemeli
    provider = OpenAICompatProvider(
        OpenAICompatConfig(model="qwen3.5:4b", thinking_enabled=False)
    )
    api_messages = provider._build_api_messages(
        ProviderRequest(messages=raw_history),
        model="qwen3.5:4b",
        thinking_enabled=False,
    )
    joined_api = "\n".join(m["content"] for m in api_messages)
    assert "İlk doğru yanıt." in joined_api
    assert "Ham yarım kalan reasoning" not in joined_api
    assert "yalnızca düşünme" not in joined_api

    # CLI prompt biçimlendiricisi de aynı şekilde filtrelemeli
    cli_prompt = format_conversation_prompt(ProviderRequest(messages=raw_history))
    assert "İlk doğru yanıt." in cli_prompt
    assert "Ham yarım kalan reasoning" not in cli_prompt
    assert "yalnızca düşünme" not in cli_prompt
