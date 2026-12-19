"""Sağlayıcı kayıt defteri: CLI ve Yerel/OpenAI uyumlu sağlayıcıları tek noktadan yönetir."""

from __future__ import annotations

import shutil
from typing import Callable

from kasif.providers.base import BaseProvider, ProviderInfo
from kasif.providers.cli import AgyCLIProvider, ClaudeCLIProvider, CodexCLIProvider
from kasif.providers.openai_compat import OpenAICompatConfig, OpenAICompatProvider


class ProviderRegistry:
    """Sistemdeki tüm sohbet sağlayıcılarını keşfeder ve örneklendirir."""

    def __init__(
        self,
        *,
        openai_config: OpenAICompatConfig | None = None,
        which_fn: Callable[[str], str | None] = shutil.which,
        cwd: str | None = None,
    ) -> None:
        self._providers: dict[str, BaseProvider] = {
            "claude": ClaudeCLIProvider(which_fn=which_fn, cwd=cwd),
            "codex": CodexCLIProvider(which_fn=which_fn, cwd=cwd),
            "agy": AgyCLIProvider(which_fn=which_fn, cwd=cwd),
            "openai_compat": OpenAICompatProvider(openai_config or OpenAICompatConfig()),
        }

    def update_openai_config(self, config: OpenAICompatConfig) -> None:
        self._providers["openai_compat"] = OpenAICompatProvider(config)

    def list_infos(self) -> list[ProviderInfo]:
        return [provider.info() for provider in self._providers.values()]

    def get(self, provider_id: str) -> BaseProvider:
        if provider_id not in self._providers:
            raise KeyError(f"Bilinmeyen sağlayıcı: {provider_id!r}")
        return self._providers[provider_id]

    def first_available_id(self) -> str:
        for provider_id, provider in self._providers.items():
            if provider.info().available:
                return provider_id
        return "openai_compat"
