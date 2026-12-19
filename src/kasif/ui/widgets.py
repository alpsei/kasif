"""Kâşif masaüstü sohbet bileşenleri: Markdown görünümü, kaynak çekmecesi, mesajlar ve ayarlar."""

from __future__ import annotations

import math
import os
from pathlib import Path
import sys
from typing import Sequence

from PySide6.QtCore import Qt, QTimer, QUrl, Signal
from PySide6.QtGui import QDesktopServices, QGuiApplication, QKeyEvent, QResizeEvent
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPlainTextEdit,
    QPushButton,
    QSizePolicy,
    QSpinBox,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

from kasif.chat_store import ChatSettings
from kasif.providers.base import MessageTokenMetrics, ProviderInfo, SourceReference
from kasif.ui.theme import build_stylesheet, load_app_icon, render_markdown_html
from kasif.ui.workers import ModelProbeWorker


def open_local_path_safely(path: str | Path) -> bool:
    """Yerel dosya yolunu işletim sisteminin varsayılan uygulamasıyla güvenli biçimde açar."""
    target = Path(path)
    if not target.exists():
        return False
    if sys.platform == "win32" and hasattr(os, "startfile"):
        try:
            os.startfile(str(target))
            return True
        except OSError:
            pass
    return bool(QDesktopServices.openUrl(QUrl.fromLocalFile(str(target))))


def open_url_safely(url: QUrl) -> bool:
    """Markdown bağlantılarındaki file:/// ve http(s):// adreslerini güvenli biçimde açar."""
    scheme = url.scheme().lower()
    if scheme == "file":
        local_path = url.toLocalFile()
        if not local_path:
            return False
        return open_local_path_safely(local_path)
    if scheme in ("http", "https", "mailto"):
        return bool(QDesktopServices.openUrl(url))
    return False


def _trim_preview(text: str, max_chars: int = 320) -> str:
    clean = " ".join(text.split())
    if len(clean) <= max_chars:
        return clean
    return clean[: max_chars - 1].rstrip() + "…"


class AutoHeightMarkdownView(QTextBrowser):
    """İç kaydırma çubuğu olmadan içeriğe göre yüksekliğini ayarlayan ve tıklanabilir link destekli Markdown görünümü."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("MarkdownBody")
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setOpenLinks(False)
        self.setOpenExternalLinks(False)
        self.setReadOnly(True)
        self.anchorClicked.connect(open_url_safely)
        self.document().setDocumentMargin(2)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self._markdown = ""

    def set_markdown(self, text: str) -> None:
        self._markdown = text
        self.setHtml(render_markdown_html(text))
        self._update_height()

    def _update_height(self) -> None:
        width = max(180, self.viewport().width())
        self.document().setTextWidth(width)
        doc_height = self.document().size().height()
        target = max(24, math.ceil(doc_height) + 8)
        if self.height() != target:
            self.setFixedHeight(target)
            self.updateGeometry()

    def resizeEvent(self, event: QResizeEvent) -> None:
        super().resizeEvent(event)
        self._update_height()


class CenteredColumnWidget(QWidget):
    """İçeriği en fazla max_width genişliğinde yatay olarak ortalar; dar ekranda tam genişlik kullanır."""

    def __init__(
        self,
        max_width: int = 780,
        *,
        min_side_margin: int = 24,
        top_margin: int = 0,
        bottom_margin: int = 0,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._max_width = max_width
        self._min_side_margin = min_side_margin
        self._top_margin = top_margin
        self._bottom_margin = bottom_margin

        self._inner_layout = QVBoxLayout(self)
        self._inner_layout.setContentsMargins(
            min_side_margin, top_margin, min_side_margin, bottom_margin
        )
        self._inner_layout.setSpacing(0)

    def set_content_widget(self, widget: QWidget) -> None:
        self._inner_layout.addWidget(widget)

    def resizeEvent(self, event: QResizeEvent) -> None:
        super().resizeEvent(event)
        extra = max(0, self.width() - self._max_width)
        side = max(self._min_side_margin, extra // 2)
        self._inner_layout.setContentsMargins(
            side, self._top_margin, side, self._bottom_margin
        )


class SourceDrawerWidget(QFrame):
    """Asistan yanıtı altında kullanılan belge parçalarını açılır/kapanır biçimde gösterir."""

    def __init__(
        self,
        sources: Sequence[SourceReference],
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("SourceDrawerFrame")
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Maximum)
        self._expanded = False
        self._sources: list[SourceReference] = []

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        self._toggle_btn = QPushButton("")
        self._toggle_btn.setObjectName("SourceToggleButton")
        self._toggle_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._toggle_btn.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed
        )
        self._toggle_btn.clicked.connect(self.toggle)
        root.addWidget(self._toggle_btn)

        self._body = QWidget()
        self._body.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Maximum
        )
        self._body_layout = QVBoxLayout(self._body)
        self._body_layout.setContentsMargins(0, 0, 0, 4)
        self._body_layout.setSpacing(0)
        self._body.setVisible(False)
        root.addWidget(self._body)

        self.set_sources(sources)

    def set_sources(self, sources: Sequence[SourceReference]) -> None:
        self._sources = list(sources)
        while self._body_layout.count():
            child = self._body_layout.takeAt(0)
            if child.widget():
                child.widget().deleteLater()

        for src in self._sources:
            row = QFrame()
            row.setObjectName("SourceItemRow")
            row.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Maximum)
            row_layout = QVBoxLayout(row)
            row_layout.setContentsMargins(12, 9, 12, 9)
            row_layout.setSpacing(5)
            row_layout.setAlignment(Qt.AlignmentFlag.AlignTop)

            header = QHBoxLayout()
            header.setContentsMargins(0, 0, 0, 0)
            header.setSpacing(8)
            header.setAlignment(Qt.AlignmentFlag.AlignVCenter)

            file_btn = QPushButton(src.filename)
            file_btn.setObjectName("SourceFileLink")
            file_btn.setToolTip(f"Dosyayı aç: {src.path}")
            file_btn.setCursor(Qt.CursorShape.PointingHandCursor)
            file_btn.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)
            file_btn.clicked.connect(lambda _=False, p=src.path: self._open_source(p))
            header.addWidget(file_btn)

            loc_badge = QLabel(src.location_label)
            loc_badge.setObjectName("SourceBadge")
            loc_badge.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
            header.addWidget(loc_badge)

            pct = max(0, min(100, int(round(src.score * 100))))
            score_badge = QLabel(f"%{pct}")
            score_badge.setObjectName("SourceScoreBadge")
            score_badge.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
            score_badge.setToolTip(f"Anlamsal benzerlik skoru: {src.score:.3f}")
            header.addWidget(score_badge)

            header.addStretch(1)
            row_layout.addLayout(header)

            snippet_lbl = QLabel(_trim_preview(src.snippet))
            snippet_lbl.setObjectName("SourceSnippet")
            snippet_lbl.setWordWrap(True)
            snippet_lbl.setSizePolicy(
                QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Maximum
            )
            snippet_lbl.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            row_layout.addWidget(snippet_lbl)

            self._body_layout.addWidget(row)

        self.setVisible(bool(self._sources))
        self._refresh_toggle_text()

    def toggle(self) -> None:
        self._expanded = not self._expanded
        self._body.setVisible(self._expanded)
        self._refresh_toggle_text()

    def _refresh_toggle_text(self) -> None:
        arrow = "▾" if self._expanded else "▸"
        count = len(self._sources)
        self._toggle_btn.setText(f"{arrow}  Kaynaklar ({count} parça)")

    @staticmethod
    def _open_source(path: str) -> None:
        open_local_path_safely(path)


class UserMessageWidget(QWidget):
    """Sağa yaslı, yumuşak tonlu kullanıcı mesajı."""

    def __init__(self, content: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Maximum)
        outer = QHBoxLayout(self)
        outer.setContentsMargins(0, 4, 0, 4)
        outer.addStretch(1)

        bubble = QFrame()
        bubble.setObjectName("UserBubble")
        bubble.setMaximumWidth(560)
        bubble_layout = QVBoxLayout(bubble)
        bubble_layout.setContentsMargins(15, 10, 15, 10)

        label = QLabel(content)
        label.setObjectName("UserMessageText")
        label.setWordWrap(True)
        label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)

        # Kısa mesajlar dar kalsın, uzun mesajlar doğal 540px genişlikte sarılsın
        longest_line = max((len(line) for line in content.splitlines()), default=0)
        approx_px = longest_line * 8 + 36
        if approx_px > 260:
            bubble.setMinimumWidth(min(540, approx_px))

        bubble_layout.addWidget(label)
        outer.addWidget(bubble)


class AssistantMessageWidget(QWidget):
    """Okuma sütunu boyunca akan, Markdown, kaynak çekmecesi ve token satırı içeren asistan yanıtı."""

    def __init__(
        self,
        content: str = "",
        *,
        sources: Sequence[SourceReference] = (),
        meta_label: str = "",
        usage: MessageTokenMetrics | None = None,
        streaming: bool = False,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Maximum)
        self._raw_text = content
        self._dirty = False

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 6, 0, 10)
        layout.setSpacing(6)

        header = QHBoxLayout()
        header.setContentsMargins(0, 0, 0, 0)
        header.setSpacing(8)

        title = QLabel("Kâşif")
        title.setObjectName("AssistantLabel")
        header.addWidget(title)

        self._meta_lbl = QLabel(meta_label)
        self._meta_lbl.setObjectName("AssistantMetaLabel")
        self._meta_lbl.setVisible(bool(meta_label))
        header.addWidget(self._meta_lbl)
        header.addStretch(1)

        self._copy_btn = QPushButton("Kopyala")
        self._copy_btn.setObjectName("QuietCopyButton")
        self._copy_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._copy_btn.clicked.connect(self._copy_content)
        self._copy_btn.setVisible(not streaming and bool(content))
        header.addWidget(self._copy_btn)
        layout.addLayout(header)

        self._view = AutoHeightMarkdownView()
        layout.addWidget(self._view)

        self._source_drawer = SourceDrawerWidget(sources)
        layout.addWidget(self._source_drawer)

        self._usage_lbl = QLabel("")
        self._usage_lbl.setObjectName("TokenUsageFooter")
        self._usage_lbl.setVisible(False)
        layout.addWidget(self._usage_lbl)
        if usage is not None:
            self.set_token_metrics(usage)

        self._render_timer = QTimer(self)
        self._render_timer.setInterval(45)
        self._render_timer.timeout.connect(self._flush_stream_render)

        if content:
            self._view.set_markdown(content)
        elif streaming:
            self._view.set_markdown("*Düşünüyor…*")

    @property
    def raw_text(self) -> str:
        return self._raw_text

    def set_status_hint(self, text: str) -> None:
        if not self._raw_text:
            self._view.set_markdown(f"*{text}*")

    def append_chunk(self, delta: str) -> None:
        self._raw_text += delta
        self._dirty = True
        if not self._render_timer.isActive():
            self._render_timer.start()

    def _flush_stream_render(self) -> None:
        if not self._dirty:
            self._render_timer.stop()
            return
        self._dirty = False
        self._view.set_markdown(self._raw_text)

    def set_sources(self, sources: Sequence[SourceReference]) -> None:
        self._source_drawer.set_sources(sources)

    def set_token_metrics(
        self,
        metrics: MessageTokenMetrics | None,
        *,
        measuring_wo: bool = False,
    ) -> None:
        if metrics is None:
            self._usage_lbl.setVisible(False)
            self._usage_lbl.setText("")
            return
        self._usage_lbl.setText(metrics.format_display(measuring_wo=measuring_wo))
        self._usage_lbl.setVisible(True)

    def finish(self, final_text: str | None = None, *, error_text: str | None = None) -> None:
        self._render_timer.stop()
        if error_text:
            body = self._raw_text.strip()
            if body:
                self._raw_text = f"{body}\n\n> **Hata:** {error_text}"
            else:
                self._raw_text = f"> **Hata:** {error_text}"
        elif final_text is not None:
            self._raw_text = final_text

        if not self._raw_text.strip():
            self._view.set_markdown("*Yanıt sonlandırıldı.*")
        else:
            self._view.set_markdown(self._raw_text)
        self._copy_btn.setVisible(bool(self._raw_text.strip()))

    def _copy_content(self) -> None:
        clipboard = QGuiApplication.clipboard()
        if clipboard is not None:
            clipboard.setText(self._raw_text)
            self._copy_btn.setText("Kopyalandı")
            QTimer.singleShot(1400, lambda: self._copy_btn.setText("Kopyala"))


class WelcomeWidget(QWidget):
    """Boş sohbet ekranında indeks durumunu ve hızlı başlangıç önerilerini gösterir."""

    prompt_selected = Signal(str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 48, 0, 24)
        layout.setSpacing(12)
        layout.setAlignment(Qt.AlignmentFlag.AlignTop)

        title = QLabel("Kâşif")
        title.setObjectName("WelcomeTitle")
        layout.addWidget(title)

        self._subtitle = QLabel(
            "Yerel belgelerinizde anlamsal arama yapın, kaynaklı yanıtlar alın."
        )
        self._subtitle.setObjectName("WelcomeSubtitle")
        self._subtitle.setWordWrap(True)
        layout.addWidget(self._subtitle)

        layout.addSpacing(10)

        starters = (
            "İndekslenmiş belgelerdeki temel konuları kısa maddelerle özetle.",
            "Başvuru şartları, süreler veya kritik kurallar nelerdir?",
            "Belgelerde geçen önemli tarih ve sayısal sınırları listele.",
        )
        for text in starters:
            btn = QPushButton(text)
            btn.setObjectName("StarterPromptButton")
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.clicked.connect(lambda _=False, t=text: self.prompt_selected.emit(t))
            layout.addWidget(btn)

    def set_index_summary(self, file_count: int, chunk_count: int) -> None:
        if file_count > 0:
            self._subtitle.setText(
                f"Arşivinizde {file_count} dosya ve {chunk_count} metin parçası hazır. "
                "Aşağıdan bir soru sorarak aramaya başlayabilirsiniz."
            )
        else:
            self._subtitle.setText(
                "Henüz indekslenmiş belge yok. Sol panelden klasör veya dosya ekleyip "
                "Yeniden indeksle düğmesine basın."
            )


class ComposerTextEdit(QPlainTextEdit):
    """Enter ile gönderen, Shift+Enter ile yeni satır ekleyen otomatik boyutlanan metin kutusu."""

    submit_requested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("ComposerInput")
        self.setPlaceholderText("Belgeleriniz hakkında bir soru sorun…")
        self.setFixedHeight(46)
        self.textChanged.connect(self._adjust_height)

    def keyPressEvent(self, event: QKeyEvent) -> None:
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            if event.modifiers() & Qt.KeyboardModifier.ShiftModifier:
                super().keyPressEvent(event)
                return
            self.submit_requested.emit()
            return
        super().keyPressEvent(event)

    def _adjust_height(self) -> None:
        doc_lines = max(1, int(self.document().size().height()))
        line_px = self.fontMetrics().lineSpacing()
        target = max(46, min(148, doc_lines * line_px + 20))
        if self.height() != target:
            self.setFixedHeight(target)


class SettingsDialog(QDialog):
    """Yerel / OpenAI uyumlu API, CLI durumu ve RAG ayarları penceresi."""

    def __init__(
        self,
        settings: ChatSettings,
        provider_infos: Sequence[ProviderInfo],
        *,
        config_path: Path,
        db_path: Path,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("SettingsDialog")
        self.setWindowTitle("Kâşif Ayarları")
        self.setWindowIcon(load_app_icon())
        self.setStyleSheet(build_stylesheet())
        self.setMinimumWidth(560)
        self._settings = settings
        self._probe_worker: ModelProbeWorker | None = None

        root = QVBoxLayout(self)
        root.setContentsMargins(18, 16, 18, 16)
        root.setSpacing(12)

        # 1. Yerel / OpenAI Uyumlu API
        api_group = QGroupBox("Yerel / OpenAI Uyumlu API (Ollama, LM Studio, Uzak Sunucu)")
        api_form = QFormLayout(api_group)
        api_form.setSpacing(10)

        self._base_url_edit = QLineEdit(settings.openai_base_url)
        self._base_url_edit.setPlaceholderText("http://localhost:11434/v1")
        api_form.addRow("Base URL:", self._base_url_edit)

        model_row = QHBoxLayout()
        self._model_combo = QComboBox()
        self._model_combo.setEditable(True)
        self._model_combo.setCurrentText(settings.openai_model)
        self._model_combo.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed
        )
        model_row.addWidget(self._model_combo, 1)

        self._probe_btn = QPushButton("Modelleri Getir")
        self._probe_btn.setObjectName("SettingsButton")
        self._probe_btn.clicked.connect(self._on_probe_models)
        model_row.addWidget(self._probe_btn)
        api_form.addRow("Model Adı:", model_row)

        key_row = QHBoxLayout()
        self._api_key_edit = QLineEdit(settings.openai_api_key)
        self._api_key_edit.setEchoMode(QLineEdit.EchoMode.Password)
        self._api_key_edit.setPlaceholderText("Yerel sunucular için boş bırakabilirsiniz")
        key_row.addWidget(self._api_key_edit, 1)

        self._show_key_btn = QPushButton("Göster")
        self._show_key_btn.setObjectName("SettingsButton")
        self._show_key_btn.setCheckable(True)
        self._show_key_btn.toggled.connect(self._on_toggle_key_visibility)
        key_row.addWidget(self._show_key_btn)
        api_form.addRow("API Key:", key_row)

        self._probe_status = QLabel("")
        self._probe_status.setObjectName("AssistantMetaLabel")
        self._probe_status.setWordWrap(True)
        api_form.addRow("", self._probe_status)
        root.addWidget(api_group)

        # 2. RAG Ayarları (Dinamik eşik veya sabit parça sayısı)
        rag_group = QGroupBox("Yerel Belge Bağlamı (RAG)")
        rag_layout = QVBoxLayout(rag_group)
        rag_layout.setSpacing(10)

        mode_row = QHBoxLayout()
        mode_row.setSpacing(10)
        mode_lbl = QLabel("Bağlam seçimi:")
        mode_row.addWidget(mode_lbl)

        self._rag_mode_combo = QComboBox()
        self._rag_mode_combo.addItem("Dinamik (Otomatik — eşik üstü)", "dynamic")
        self._rag_mode_combo.addItem("Sabit parça sayısı", "fixed")
        self._rag_mode_combo.setCurrentIndex(0 if settings.rag_dynamic else 1)
        self._rag_mode_combo.currentIndexChanged.connect(self._on_rag_mode_changed)
        mode_row.addWidget(self._rag_mode_combo, 1)
        rag_layout.addLayout(mode_row)

        limits_row = QHBoxLayout()
        limits_row.setSpacing(12)

        self._top_k_label = QLabel("Üst sınır (aday):")
        limits_row.addWidget(self._top_k_label)
        self._top_k_spin = QSpinBox()
        self._top_k_spin.setRange(1, 20)
        self._top_k_spin.setFixedWidth(84)
        self._top_k_spin.setValue(settings.rag_top_k)
        limits_row.addWidget(self._top_k_spin)

        limits_row.addSpacing(10)

        self._threshold_label = QLabel("Benzerlik eşiği:")
        limits_row.addWidget(self._threshold_label)
        self._threshold_spin = QDoubleSpinBox()
        self._threshold_spin.setRange(0.10, 0.95)
        self._threshold_spin.setSingleStep(0.05)
        self._threshold_spin.setDecimals(2)
        self._threshold_spin.setFixedWidth(88)
        self._threshold_spin.setValue(settings.rag_min_score)
        limits_row.addWidget(self._threshold_spin)

        limits_row.addStretch(1)
        rag_layout.addLayout(limits_row)

        self._rag_for_cli_check = QCheckBox(
            "CLI sağlayıcılarına yerel belge bağlamı ekle"
        )
        self._rag_for_cli_check.setChecked(settings.rag_for_cli)
        rag_layout.addWidget(self._rag_for_cli_check)

        self._strict_rag_check = QCheckBox("Sadece belgelerden yanıtla (Katı RAG)")
        self._strict_rag_check.setChecked(settings.strict_rag)
        self._strict_rag_check.setToolTip(
            "Açık olduğunda model yalnızca indekslenmiş belge parçalarını kullanır; "
            "uygun parça yoksa gereksiz model çağrısı yapmadan bulunamadı yanıtı verir."
        )
        rag_layout.addWidget(self._strict_rag_check)
        root.addWidget(rag_group)
        self._on_rag_mode_changed()

        # 3. CLI Sağlayıcı Durumu
        cli_group = QGroupBox("CLI Sağlayıcı Durumu (Abonelik Tabanlı)")
        cli_layout = QVBoxLayout(cli_group)
        cli_layout.setSpacing(6)
        for info in provider_infos:
            if info.kind != "cli":
                continue
            status_text = (
                f"{info.label}: Kurulu ({info.executable})"
                if info.available
                else f"{info.label}: Kurulu değil"
            )
            lbl = QLabel(status_text)
            lbl.setWordWrap(True)
            lbl.setStyleSheet(
                "color: #166534; font-size: 12px;"
                if info.available
                else "color: #6B7A89; font-size: 12px;"
            )
            cli_layout.addWidget(lbl)
        root.addWidget(cli_group)

        # 4. Yapılandırma Bilgisi
        meta_lbl = QLabel(f"Yapılandırma: {config_path}\nİndeks veritabanı: {db_path}")
        meta_lbl.setObjectName("AssistantMetaLabel")
        meta_lbl.setWordWrap(True)
        root.addWidget(meta_lbl)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel
        )
        save_btn = buttons.button(QDialogButtonBox.StandardButton.Save)
        cancel_btn = buttons.button(QDialogButtonBox.StandardButton.Cancel)
        save_btn.setText("Kaydet")
        save_btn.setObjectName("SendButton")
        save_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        cancel_btn.setText("İptal")
        cancel_btn.setObjectName("SettingsButton")
        cancel_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        root.addWidget(buttons)

    def _on_rag_mode_changed(self) -> None:
        is_dynamic = self._rag_mode_combo.currentData() == "dynamic"
        self._threshold_label.setEnabled(is_dynamic)
        self._threshold_spin.setEnabled(is_dynamic)
        self._top_k_label.setText("Üst sınır (aday):" if is_dynamic else "Parça sayısı:")

    def _on_toggle_key_visibility(self, checked: bool) -> None:
        self._api_key_edit.setEchoMode(
            QLineEdit.EchoMode.Normal if checked else QLineEdit.EchoMode.Password
        )
        self._show_key_btn.setText("Gizle" if checked else "Göster")

    def _on_probe_models(self) -> None:
        self._probe_btn.setEnabled(False)
        self._probe_status.setText("Sunucuya bağlanılıyor…")
        self._probe_worker = ModelProbeWorker(
            self._base_url_edit.text().strip(),
            self._api_key_edit.text().strip(),
            parent=self,
        )
        self._probe_worker.models_loaded.connect(self._on_models_loaded)
        self._probe_worker.failed.connect(self._on_probe_failed)
        self._probe_worker.start()

    def _on_models_loaded(self, models: list[str]) -> None:
        self._probe_btn.setEnabled(True)
        current = self._model_combo.currentText().strip()
        self._model_combo.clear()
        for model_id in models:
            self._model_combo.addItem(model_id)
        if current:
            self._model_combo.setCurrentText(current)
        elif models:
            self._model_combo.setCurrentIndex(0)
        if models:
            self._probe_status.setText(f"{len(models)} model bulundu.")
        else:
            self._probe_status.setText("Bağlantı başarılı ancak model listesi boş döndü.")

    def _on_probe_failed(self, error: str) -> None:
        self._probe_btn.setEnabled(True)
        self._probe_status.setText(error)

    def updated_settings(self) -> ChatSettings:
        is_dynamic = self._rag_mode_combo.currentData() == "dynamic"
        return ChatSettings(
            active_provider=self._settings.active_provider,
            cli_models=dict(self._settings.cli_models),
            openai_base_url=self._base_url_edit.text().strip() or "http://localhost:11434/v1",
            openai_model=self._model_combo.currentText().strip() or "llama3.2",
            openai_api_key=self._api_key_edit.text().strip(),
            rag_top_k=int(self._top_k_spin.value()),
            rag_dynamic=is_dynamic,
            rag_min_score=round(float(self._threshold_spin.value()), 2),
            rag_for_cli=bool(self._rag_for_cli_check.isChecked()),
            strict_rag=bool(self._strict_rag_check.isChecked()),
            compare_bilge_tokens=self._settings.compare_bilge_tokens,
        )
