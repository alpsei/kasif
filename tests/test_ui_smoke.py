"""PySide6 masaüstü arayüzü için ekransız (offscreen) duman, link, token ve ayar testleri."""

from __future__ import annotations

import os
from pathlib import Path
import sys

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
PySide6 = pytest.importorskip("PySide6")

from PySide6.QtCore import QUrl
from PySide6.QtGui import QStandardItemModel
from PySide6.QtWidgets import QApplication

from kasif.chat_store import ChatSettings
from kasif.gui import _set_windows_app_user_model_id
from kasif.providers.base import (
    STRICT_RAG_NOT_FOUND_MESSAGE,
    BaseProvider,
    ChatMessage,
    MessageTokenMetrics,
    ProviderInfo,
    ProviderRequest,
    SourceReference,
    TokenUsage,
)
from kasif.providers.registry import ProviderRegistry
from kasif.ui.main_window import KasifMainWindow
from kasif.ui.theme import (
    CHECK_WHITE_SVG_PATH,
    ICON_ICO_PATH,
    ICON_PNG_PATH,
    ICON_SVG_PATH,
    build_stylesheet,
    load_app_icon,
    render_markdown_html,
)
from kasif.ui.widgets import (
    AssistantMessageWidget,
    SettingsDialog,
    SourceDrawerWidget,
    open_url_safely,
)
from kasif.ui.workers import ChatWorker, EmbedderCache


@pytest.fixture(scope="module")
def qapp():
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def test_main_window_disables_uninstalled_cli_and_has_default_off_compare_toggle(
    qapp, tmp_path: Path
) -> None:
    cfg_file = tmp_path / "kasif.toml"
    db_file = tmp_path / "index.db"
    doc_file = tmp_path / "ornek.md"
    doc_file.write_text("# Başlık\n\nÖrnek belge içeriği.\n", encoding="utf-8")

    cfg_file.write_text(
        f'[index]\nfolders = ["{doc_file.as_posix()}"]\ndb = "{db_file.as_posix()}"\n',
        encoding="utf-8",
    )

    fake_bins = {"claude": "C:/bin/claude.exe", "agy": "C:/bin/agy.exe", "codex": None}
    registry = ProviderRegistry(which_fn=lambda name: fake_bins.get(name))

    window = KasifMainWindow(cfg_file, registry=registry)
    try:
        model = window._provider_combo.model()
        assert isinstance(model, QStandardItemModel)
        items = [model.item(i) for i in range(model.rowCount())]
        codex_item = next(it for it in items if "Codex" in it.text())
        claude_item = next(it for it in items if "Claude" in it.text())

        assert codex_item.isEnabled() is False
        assert "Kurulu değil" in codex_item.text()
        assert claude_item.isEnabled() is True
        assert window._source_list.count() == 1
        assert window._compare_toggle.isChecked() is False
        assert "Token Karşılaştırma" in window._compare_toggle.text()
    finally:
        window.close()


def test_markdown_renders_clickable_file_links_and_opens_safely(
    qapp, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sample_csv = tmp_path / "donanim_envanteri.csv"
    sample_csv.write_text("Cihaz,Adet\nLaptop,3\n", encoding="utf-8")
    file_url = sample_csv.as_uri()

    rendered = render_markdown_html(
        f"Kaynak dosya: [donanim_envanteri.csv]({file_url}) ve [engelli](javascript:alert(1))"
    )
    assert f'href="{file_url}"' in rendered
    assert ">donanim_envanteri.csv</a>" in rendered
    assert 'href="javascript:' not in rendered

    opened: list[str] = []
    if sys.platform == "win32":
        monkeypatch.setattr(os, "startfile", lambda p: opened.append(p))
    else:
        monkeypatch.setattr(
            "kasif.ui.widgets.QDesktopServices.openUrl",
            lambda u: opened.append(u.toLocalFile()) or True,
        )

    assert open_url_safely(QUrl(file_url)) is True
    assert len(opened) == 1
    assert Path(opened[0]).resolve() == sample_csv.resolve()
    assert open_url_safely(QUrl((tmp_path / "yok.csv").as_uri())) is False


def test_source_drawer_token_footer_and_dynamic_rag_settings_dialog(
    qapp, tmp_path: Path
) -> None:
    src = SourceReference(
        path=str(tmp_path / "kyk.pdf"),
        start_line=3,
        end_line=4,
        tur="belge",
        score=0.88,
        snippet="Başvuru koşulları yönetmelikte belirtilmiştir.",
    )
    drawer = SourceDrawerWidget([src])
    assert drawer._body.isHidden() is True
    assert "1 parça" in drawer._toggle_btn.text()
    drawer.toggle()
    assert drawer._body.isHidden() is False

    metrics = MessageTokenMetrics(
        with_bilge=TokenUsage(total_tokens=380),
        without_bilge=TokenUsage(total_tokens=4920),
        compare_enabled=True,
    )
    msg_widget = AssistantMessageWidget(
        "## Özet\n\n- Madde 1\n- [kyk.pdf](file:///C:/kyk.pdf)",
        sources=[src],
        meta_label="Agy CLI",
        usage=metrics,
    )
    assert "Madde 1" in msg_widget.raw_text
    assert msg_widget._view.openLinks() is False
    assert (
        msg_widget._usage_lbl.text()
        == "w-bilge: 380 token  |  wo-bilge: 4920 token (%92 tasarruf)"
    )

    single_metrics = MessageTokenMetrics(
        with_bilge=TokenUsage(total_tokens=380),
        compare_enabled=False,
    )
    msg_widget.set_token_metrics(single_metrics)
    assert msg_widget._usage_lbl.text() == "w-bilge: 380 token"

    registry = ProviderRegistry(which_fn=lambda name: "claude" if name == "claude" else None)
    dialog = SettingsDialog(
        ChatSettings(),
        registry.list_infos(),
        config_path=tmp_path / "kasif.toml",
        db_path=tmp_path / "index.db",
    )
    assert dialog._threshold_spin.isEnabled() is True
    assert dialog._threshold_spin.value() == pytest.approx(0.45)
    assert dialog._strict_rag_check.isChecked() is False

    dialog._base_url_edit.setText("http://localhost:1234/v1")
    dialog._model_combo.setCurrentText("gemma3:4b")
    dialog._top_k_spin.setValue(10)
    dialog._threshold_spin.setValue(0.65)
    dialog._strict_rag_check.setChecked(True)
    updated_dyn = dialog.updated_settings()
    assert updated_dyn.openai_base_url == "http://localhost:1234/v1"
    assert updated_dyn.openai_model == "gemma3:4b"
    assert updated_dyn.rag_dynamic is True
    assert updated_dyn.rag_top_k == 10
    assert updated_dyn.rag_min_score == 0.65
    assert updated_dyn.strict_rag is True

    # Sabit moda geçince eşik kutusu devre dışı kalmalı
    dialog._rag_mode_combo.setCurrentIndex(1)
    assert dialog._threshold_spin.isEnabled() is False
    updated_fixed = dialog.updated_settings()
    assert updated_fixed.rag_dynamic is False


def test_chat_worker_strict_rag_short_circuits_without_calling_provider(
    qapp, tmp_path: Path
) -> None:
    cfg_file = tmp_path / "kasif.toml"
    db_file = tmp_path / "empty_index.db"
    cfg_file.write_text(
        f'[index]\nfolders = []\ndb = "{db_file.as_posix()}"\n',
        encoding="utf-8",
    )

    called = {"count": 0}

    class _CountingProvider(BaseProvider):
        def info(self) -> ProviderInfo:
            return ProviderInfo(id="fake", label="Fake", kind="api", available=True)

        def stream(self, request: ProviderRequest, *, cancel_event=None):
            called["count"] += 1
            yield "Bu yanıt üretilmemeli"

    received: list[tuple[str, list[SourceReference], MessageTokenMetrics | None]] = []
    worker = ChatWorker(
        provider=_CountingProvider(),
        messages=[ChatMessage(role="user", content="Belgelerde olmayan soru")],
        model="",
        use_rag=True,
        rag_top_k=8,
        rag_dynamic=True,
        rag_min_score=0.45,
        strict_rag=True,
        compare_bilge=False,
        config_path=cfg_file,
        embedder_cache=EmbedderCache(),
    )
    worker.finished_ok.connect(
        lambda text, sources, metrics: received.append((text, sources, metrics))
    )
    worker.run()

    assert called["count"] == 0
    assert len(received) == 1
    text, sources, metrics = received[0]
    assert text == STRICT_RAG_NOT_FOUND_MESSAGE
    assert sources == []
    assert metrics is not None
    assert metrics.with_bilge is not None
    assert metrics.with_bilge.effective_total == 0
    assert metrics.format_display() == "w-bilge: 0 token"


def test_app_icon_assets_and_dark_mode_safe_settings_qss(
    qapp, tmp_path: Path
) -> None:
    assert ICON_SVG_PATH.exists()
    assert ICON_PNG_PATH.exists()
    assert ICON_ICO_PATH.exists()
    assert CHECK_WHITE_SVG_PATH.exists()

    icon = load_app_icon()
    assert icon.isNull() is False

    qss = build_stylesheet()
    assert "QDialog#SettingsDialog QLabel" in qss
    assert "QDialog#SettingsDialog QCheckBox" in qss
    assert "QCheckBox::indicator" in qss
    assert "#1E293B" in qss

    cfg_file = tmp_path / "kasif.toml"
    db_file = tmp_path / "index.db"
    cfg_file.write_text(f'[index]\nfolders = []\ndb = "{db_file.as_posix()}"\n', encoding="utf-8")

    registry = ProviderRegistry(which_fn=lambda _: None)
    window = KasifMainWindow(cfg_file, registry=registry)
    dialog = SettingsDialog(
        ChatSettings(),
        registry.list_infos(),
        config_path=cfg_file,
        db_path=db_file,
        parent=window,
    )
    try:
        assert window.windowIcon().isNull() is False
        assert dialog.windowIcon().isNull() is False
        assert callable(_set_windows_app_user_model_id)
    finally:
        dialog.close()
        window.close()
