"""CLI tabanlı sohbet sağlayıcıları (claude, agy, codex) — MCP'siz vanilla mod ve token takibi."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
from typing import Any, Callable, Iterator

if sys.version_info >= (3, 11):
    import tomllib
else:  # pragma: no cover
    import tomli as tomllib

from kasif.providers.base import (
    BaseProvider,
    ProviderError,
    ProviderInfo,
    ProviderRequest,
    TokenUsage,
    format_conversation_prompt,
)

DEFAULT_MODEL_PLACEHOLDER = "Varsayılan"


def _ensure_vanilla_dir() -> Path:
    """Proje/workspace MCP ve kural keşfini önleyen boş çalışma dizini döndürür."""
    candidates = [
        Path.home() / ".kasif" / ".vanilla_cwd",
        Path(tempfile.gettempdir()) / "kasif_vanilla_cwd",
    ]
    for candidate in candidates:
        try:
            candidate.mkdir(parents=True, exist_ok=True)
            return candidate
        except OSError:
            continue
    return Path(tempfile.gettempdir())


def _ensure_empty_mcp_config() -> Path:
    """Claude CLI `--strict-mcp-config` için boş `{"mcpServers": {}}` dosyası oluşturur."""
    base = _ensure_vanilla_dir()
    cfg_path = base / "empty_mcp.json"
    content = '{"mcpServers": {}}\n'
    try:
        if not cfg_path.exists() or cfg_path.read_text(encoding="utf-8") != content:
            cfg_path.write_text(content, encoding="utf-8")
        return cfg_path
    except OSError:
        fallback = Path(tempfile.gettempdir()) / "kasif_empty_mcp.json"
        fallback.write_text(content, encoding="utf-8")
        return fallback


def _discover_codex_mcp_servers(config_path: Path | None = None) -> list[str]:
    """~/.codex/config.toml içindeki MCP sunucu adlarını okur (devre dışı bırakmak için)."""
    names: set[str] = {"kasif"}
    target = config_path or (Path.home() / ".codex" / "config.toml")
    if target.exists() and target.is_file():
        try:
            data = tomllib.loads(target.read_text(encoding="utf-8"))
            servers = data.get("mcp_servers")
            if isinstance(servers, dict):
                for key in servers:
                    key_str = str(key).strip()
                    if key_str:
                        names.add(key_str)
        except Exception:
            pass
    return sorted(names)


def _opt_int(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _parse_usage_dict(raw: Any) -> TokenUsage | None:
    if not isinstance(raw, dict):
        return None
    inp = _opt_int(raw.get("input_tokens"))
    if inp is None:
        inp = _opt_int(raw.get("prompt_tokens"))

    # Claude cache token alanları varsa toplam girdi tokenine ekle
    cache_create = _opt_int(raw.get("cache_creation_input_tokens")) or 0
    cache_read = _opt_int(raw.get("cache_read_input_tokens")) or 0
    if inp is not None and (cache_create or cache_read):
        inp = inp + cache_create + cache_read

    out = _opt_int(raw.get("output_tokens"))
    if out is None:
        out = _opt_int(raw.get("completion_tokens"))

    tot = _opt_int(raw.get("total_tokens"))
    if tot is None and (inp is not None or out is not None):
        tot = (inp or 0) + (out or 0)

    if inp is None and out is None and tot is None:
        return None
    return TokenUsage(input_tokens=inp, output_tokens=out, total_tokens=tot)


def _terminate_process(proc: subprocess.Popen[str]) -> None:
    if proc.poll() is not None:
        return
    try:
        proc.terminate()
        proc.wait(timeout=2.0)
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass


def _extract_text_from_content(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                if item.get("type") in (None, "text", "output_text"):
                    text = item.get("text")
                    if isinstance(text, str):
                        parts.append(text)
        return "".join(parts)
    return ""


class CLIProvider(BaseProvider):
    """Alt süreç (subprocess) üzerinden MCP'siz vanilla modda çalışan CLI sağlayıcı tabanı."""

    provider_id: str = ""
    provider_label: str = ""
    binary_name: str = ""
    default_models: tuple[str, ...] = (DEFAULT_MODEL_PLACEHOLDER,)
    pass_prompt_via_stdin: bool = True

    def __init__(
        self,
        *,
        which_fn: Callable[[str], str | None] = shutil.which,
        cwd: str | None = None,
    ) -> None:
        self._which = which_fn
        # MCP/proje kuralı keşfini engellemek için varsayılan olarak boş vanilla dizini kullan
        self._cwd = cwd or str(_ensure_vanilla_dir())

    def resolve_executable(self) -> str | None:
        return self._which(self.binary_name)

    def info(self) -> ProviderInfo:
        exe = self.resolve_executable()
        available = exe is not None
        reason = "" if available else f"Sistemde '{self.binary_name}' komutu bulunamadı."
        return ProviderInfo(
            id=self.provider_id,
            label=self.provider_label,
            kind="cli",
            available=available,
            unavailable_reason=reason,
            default_model=self.default_models[0] if self.default_models else "",
            models=self.default_models,
            executable=exe,
        )

    def build_command(self, executable: str, model: str, prompt: str = "") -> list[str]:
        raise NotImplementedError

    def parse_output_line(self, raw_line: str, state: dict[str, Any]) -> str:
        """Varsayılan olarak düz metin satırını doğrudan akışa verir."""
        return raw_line

    def stream(
        self,
        request: ProviderRequest,
        *,
        cancel_event: threading.Event | None = None,
    ) -> Iterator[str]:
        exe = self.resolve_executable()
        if exe is None:
            raise ProviderError(
                f"{self.provider_label} bu sistemde kurulu değil ('{self.binary_name}' PATH üzerinde bulunamadı)."
            )

        selected_model = request.model.strip()
        if selected_model == DEFAULT_MODEL_PLACEHOLDER:
            selected_model = ""

        prompt_text = format_conversation_prompt(request)
        cmd = self.build_command(exe, selected_model, prompt_text)

        popen_kwargs: dict[str, Any] = {
            "stdin": subprocess.PIPE if self.pass_prompt_via_stdin else subprocess.DEVNULL,
            "stdout": subprocess.PIPE,
            "stderr": subprocess.PIPE,
            "text": True,
            "encoding": "utf-8",
            "errors": "replace",
            "bufsize": 1,
            "cwd": self._cwd,
        }
        if sys.platform == "win32":
            no_window = getattr(subprocess, "CREATE_NO_WINDOW", 0)
            if no_window:
                popen_kwargs["creationflags"] = no_window

        try:
            proc = subprocess.Popen(cmd, **popen_kwargs)
        except OSError as exc:
            raise ProviderError(f"{self.provider_label} başlatılamadı: {exc}") from exc

        stderr_lines: list[str] = []

        def _drain_stderr() -> None:
            if proc.stderr is None:
                return
            try:
                for err_line in proc.stderr:
                    stderr_lines.append(err_line)
            except Exception:
                pass

        stderr_thread = threading.Thread(target=_drain_stderr, daemon=True)
        stderr_thread.start()

        done_event = threading.Event()

        def _watch_cancel() -> None:
            if cancel_event is None:
                return
            while not done_event.is_set():
                if cancel_event.wait(0.08):
                    _terminate_process(proc)
                    return

        cancel_thread = threading.Thread(target=_watch_cancel, daemon=True)
        if cancel_event is not None:
            cancel_thread.start()

        state: dict[str, Any] = {
            "saw_deltas": False,
            "emitted_text": "",
            "error": None,
            "usage": None,
        }

        try:
            if self.pass_prompt_via_stdin and proc.stdin is not None:
                try:
                    proc.stdin.write(prompt_text)
                    proc.stdin.close()
                except OSError:
                    pass

            if proc.stdout is not None:
                for raw_line in proc.stdout:
                    if cancel_event is not None and cancel_event.is_set():
                        break
                    chunk = self.parse_output_line(raw_line, state)
                    if state.get("error"):
                        raise ProviderError(str(state["error"]))
                    if chunk:
                        state["emitted_text"] += chunk
                        yield chunk

            return_code = proc.wait()
            stderr_thread.join(timeout=1.5)

            if isinstance(state.get("usage"), TokenUsage):
                request.usage = state["usage"]

            if cancel_event is not None and cancel_event.is_set():
                return

            if return_code != 0 and not state["emitted_text"]:
                err_msg = "".join(stderr_lines).strip() or f"Çıkış kodu: {return_code}"
                raise ProviderError(f"{self.provider_label} hata döndürdü: {err_msg}")
        finally:
            done_event.set()
            _terminate_process(proc)


class ClaudeCLIProvider(CLIProvider):
    """Claude Code CLI sağlayıcısı (MCP'siz vanilla `--strict-mcp-config --tools ""`)."""

    provider_id = "claude"
    provider_label = "Claude CLI"
    binary_name = "claude"
    default_models = (DEFAULT_MODEL_PLACEHOLDER, "sonnet", "opus", "haiku")

    def build_command(self, executable: str, model: str, prompt: str = "") -> list[str]:
        empty_mcp = _ensure_empty_mcp_config()
        cmd = [
            executable,
            "-p",
            "--output-format",
            "stream-json",
            "--verbose",
            "--include-partial-messages",
            "--strict-mcp-config",
            "--mcp-config",
            str(empty_mcp),
            "--tools",
            "",
            "--disable-slash-commands",
            "--no-session-persistence",
        ]
        if model:
            cmd.extend(["--model", model])
        return cmd

    def parse_output_line(self, raw_line: str, state: dict[str, Any]) -> str:
        stripped = raw_line.strip()
        if not stripped:
            return ""
        try:
            payload = json.loads(stripped)
        except json.JSONDecodeError:
            return raw_line

        if not isinstance(payload, dict):
            return ""

        event_type = payload.get("type")

        # 1. Token bazlı akış parçaları (--include-partial-messages)
        if event_type == "stream_event":
            event = payload.get("event")
            if isinstance(event, dict) and event.get("type") == "content_block_delta":
                delta = event.get("delta")
                if isinstance(delta, dict) and delta.get("type") == "text_delta":
                    text = delta.get("text", "")
                    if isinstance(text, str) and text:
                        state["saw_deltas"] = True
                        return text
            return ""

        # 2. Tam asistan mesajı (kullanım + yedek metin)
        if event_type == "assistant":
            message = payload.get("message")
            if isinstance(message, dict):
                usage = _parse_usage_dict(message.get("usage"))
                if usage is not None:
                    state["usage"] = usage
                if not state["saw_deltas"]:
                    full_text = _extract_text_from_content(message.get("content"))
                    already = state["emitted_text"]
                    if full_text and full_text.startswith(already):
                        return full_text[len(already) :]
                    if full_text and not already:
                        return full_text
            return ""

        # 3. Sonuç olayı (token kullanımı, hata kontrolü + yedek sonuç metni)
        if event_type == "result":
            usage = _parse_usage_dict(payload.get("usage"))
            if usage is not None:
                state["usage"] = usage
            if payload.get("is_error"):
                state["error"] = str(payload.get("result") or "Bilinmeyen Claude CLI hatası")
                return ""
            if not state["emitted_text"]:
                result_text = payload.get("result")
                if isinstance(result_text, str) and result_text:
                    return result_text
            return ""

        return ""


class AgyCLIProvider(CLIProvider):
    """Antigravity CLI sağlayıcısı (izole vanilla `--no-server --disable-slash-commands --new-project`)."""

    provider_id = "agy"
    provider_label = "Agy CLI"
    binary_name = "agy"
    default_models = (DEFAULT_MODEL_PLACEHOLDER,)
    pass_prompt_via_stdin = False

    def build_command(self, executable: str, model: str, prompt: str = "") -> list[str]:
        cmd = [
            executable,
            "--no-server",
            "--disable-slash-commands",
            "--new-project",
            "--output-format",
            "stream-json",
        ]
        if model:
            cmd.extend(["--model", model])
        cmd.append(f"-p={prompt}")
        return cmd

    def parse_output_line(self, raw_line: str, state: dict[str, Any]) -> str:
        stripped = raw_line.strip()
        if not stripped:
            return ""
        try:
            payload = json.loads(stripped)
        except json.JSONDecodeError:
            return raw_line

        if not isinstance(payload, dict):
            return ""

        event_name = str(payload.get("event") or payload.get("type") or "")

        # Başlatma olayını yok say
        if event_name == "init":
            return ""

        # Hata olayları
        if payload.get("is_error") or event_name == "error":
            err = payload.get("error") or payload.get("message") or payload.get("result")
            state["error"] = str(err or "Bilinmeyen Agy CLI hatası")
            return ""

        # Gerçek agy stream-json akış parçası: {"event":"step_update","step_update":{...}}
        if event_name == "step_update":
            step = payload.get("step_update")
            if not isinstance(step, dict):
                return ""
            step_type = step.get("step_type")
            if step_type != "agent_response":
                return ""
            text_delta = step.get("text_delta")
            if isinstance(text_delta, str) and text_delta:
                state["saw_deltas"] = True
                return text_delta
            return ""

        # Gerçek agy stream-json sonuç satırı: {"event":"result","result":{"status":"SUCCESS","response":"...","usage":{...}}}
        if event_name == "result":
            result_obj = payload.get("result")
            if isinstance(result_obj, dict):
                usage = _parse_usage_dict(result_obj.get("usage") or payload.get("usage"))
                if usage is not None:
                    state["usage"] = usage
                status = str(result_obj.get("status", "")).upper()
                if status in ("ERROR", "FAILED", "FAILURE") or result_obj.get("error"):
                    err = (
                        result_obj.get("error")
                        or result_obj.get("message")
                        or f"Agy CLI başarısız oldu ({status})"
                    )
                    state["error"] = str(err)
                    return ""
                if not state["saw_deltas"] and not state["emitted_text"]:
                    response_text = result_obj.get("response")
                    if isinstance(response_text, str) and response_text:
                        return response_text
                return ""

            usage = _parse_usage_dict(payload.get("usage"))
            if usage is not None:
                state["usage"] = usage
            if not state["saw_deltas"] and not state["emitted_text"]:
                res = result_obj or payload.get("text")
                if isinstance(res, str) and res:
                    return res
            return ""

        return ""


class CodexCLIProvider(CLIProvider):
    """OpenAI Codex CLI sağlayıcısı (MCP sunucuları devre dışı `codex exec --json`)."""

    provider_id = "codex"
    provider_label = "Codex CLI"
    binary_name = "codex"
    default_models = (DEFAULT_MODEL_PLACEHOLDER,)

    def build_command(self, executable: str, model: str, prompt: str = "") -> list[str]:
        cmd = [executable, "exec", "--json"]
        for server_name in _discover_codex_mcp_servers():
            cmd.extend(["-c", f"mcp_servers.{server_name}.enabled=false"])
        if model:
            cmd.extend(["--model", model])
        cmd.append("-")
        return cmd

    def parse_output_line(self, raw_line: str, state: dict[str, Any]) -> str:
        stripped = raw_line.strip()
        if not stripped:
            return ""
        try:
            payload = json.loads(stripped)
        except json.JSONDecodeError:
            return raw_line

        if not isinstance(payload, dict):
            return ""

        event_type = str(payload.get("type", ""))
        if event_type in ("error", "turn.failed"):
            err = payload.get("error") or payload.get("message")
            if isinstance(err, dict):
                err = err.get("message") or str(err)
            state["error"] = str(err or "Bilinmeyen Codex CLI hatası")
            return ""

        if event_type == "turn.completed":
            usage = _parse_usage_dict(payload.get("usage"))
            if usage is not None:
                state["usage"] = usage
            return ""

        if event_type in ("item.agent_message.delta", "agent_message_delta", "delta"):
            delta = payload.get("delta") or payload.get("text")
            if isinstance(delta, str) and delta:
                state["saw_deltas"] = True
                return delta
            return ""

        if event_type == "item.completed" and not state["saw_deltas"]:
            item = payload.get("item")
            if isinstance(item, dict) and item.get("type") in ("agent_message", "message"):
                text = item.get("text") or _extract_text_from_content(item.get("content"))
                if isinstance(text, str) and text:
                    return text
            return ""

        return ""
