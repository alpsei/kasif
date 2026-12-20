"""Kâşif ana masaüstü penceresi: Sol panel (sohbet + indeks) ve sağ sohbet alanı."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QPixmap, QStandardItem, QStandardItemModel
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from kasif.chat_store import (
    ChatSessionRecord,
    ChatSettings,
    ChatStore,
    load_chat_settings,
    make_session_title,
    save_chat_settings,
)
from kasif.config import load_config, yol_cikar, yol_ekle
from kasif.indexer import IndexStats
from kasif.providers.base import (
    ChatMessage,
    MessageTokenMetrics,
    SourceReference,
    filter_conversation_history,
)
from kasif.providers.registry import ProviderRegistry
from kasif.store import IndexStore
from kasif.ui.theme import ICON_PNG_PATH, build_stylesheet, load_app_icon
from kasif.ui.widgets import (
    AssistantMessageWidget,
    CenteredColumnWidget,
    ComposerTextEdit,
    SettingsDialog,
    UserMessageWidget,
    WelcomeWidget,
)
from kasif.ui.workers import (
    ChatWorker,
    EmbedderCache,
    IndexWorker,
)

_FILE_DIALOG_FILTER = (
    "Desteklenen Dosyalar (*.md *.txt *.pdf *.docx *.xlsx *.csv *.html *.htm *.pptx "
    "*.py *.js *.jsx *.ts *.tsx *.c *.h *.cpp *.hpp *.cs);;"
    "Belgeler (*.md *.txt *.pdf *.docx *.xlsx *.csv *.html *.htm *.pptx);;"
    "Kod Dosyaları (*.py *.js *.jsx *.ts *.tsx *.c *.h *.cpp *.hpp *.cs);;"
    "Tüm Dosyalar (*.*)"
)


def format_stats_summary(stats: IndexStats) -> str:
    """İndeksleme sonucunu kullanıcıya gösterilecek kısa Türkçe özete çevirir."""
    summary = (
        f"Tamamlandı: {stats.added} eklendi, {stats.updated} güncellendi, "
        f"{stats.unchanged} değişmedi, {stats.deleted} silindi, "
        f"{stats.chunks_indexed} parça indekslendi"
    )
    if stats.images_extracted > 0:
        summary += f", {stats.images_extracted} görsel çıkarıldı"
    if stats.skipped > 0:
        summary += f", {stats.skipped} öğe atlandı"
    return summary + "."


def _path_badge(path: Path) -> tuple[str, str]:
    if not path.exists():
        return "Eksik", "#F59E0B"
    if path.is_dir():
        return "Klasör", "#7CC4E4"
    return "Dosya", "#94A8B8"


class KasifMainWindow(QMainWindow):
    """Tarayıcısız, yerel PySide6 Kâşif Sohbet ve İndeks Yöneticisi."""

    def __init__(
        self,
        config_path: Path,
        *,
        chat_store: ChatStore | None = None,
        registry: ProviderRegistry | None = None,
    ) -> None:
        super().__init__()
        self.config_path = config_path.resolve()
        self.config = load_config(self.config_path)

        db_dir = (
            self.config.index.db.parent
            if str(self.config.index.db) != ":memory:"
            else self.config_path.parent
        )
        self._settings_path = db_dir / "chat_settings.json"
        self._settings: ChatSettings = load_chat_settings(self._settings_path)
        self._chat_store = chat_store or ChatStore(db_dir / "chat.db")
        self._owns_chat_store = chat_store is None

        self._registry = registry or ProviderRegistry(
            openai_config=self._settings.openai_config(),
        )
        self._embedder_cache = EmbedderCache()
        self._index_worker: IndexWorker | None = None
        self._chat_worker: ChatWorker | None = None
        self._active_session_id: int | None = None
        self._active_assistant_widget: AssistantMessageWidget | None = None
        self._active_messages: list[ChatMessage] = []
        self._auto_scroll = True

        self.setWindowTitle("Kâşif")
        self.setWindowIcon(load_app_icon())
        self.resize(1180, 760)
        self.setMinimumSize(860, 560)
        self.setStyleSheet(build_stylesheet())

        self._build_ui()
        self._populate_providers()
        self.refresh_sources()
        self.refresh_sessions()
        self._show_welcome_state()

    def closeEvent(self, event) -> None:
        if self._chat_worker is not None and self._chat_worker.isRunning():
            self._chat_worker.stop()
            self._chat_worker.wait(1500)
        if self._index_worker is not None and self._index_worker.isRunning():
            self._index_worker.wait(1500)
        if self._owns_chat_store:
            self._chat_store.close()
        super().closeEvent(event)

    # ===== Arayüz Kurulumu =====

    def _build_ui(self) -> None:
        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setHandleWidth(1)
        splitter.setChildrenCollapsible(False)

        splitter.addWidget(self._build_sidebar())
        splitter.addWidget(self._build_chat_area())
        splitter.setSizes([290, 890])
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)

        self.setCentralWidget(splitter)

    def _build_sidebar(self) -> QWidget:
        sidebar = QWidget()
        sidebar.setObjectName("Sidebar")
        sidebar.setMinimumWidth(250)
        sidebar.setMaximumWidth(400)

        layout = QVBoxLayout(sidebar)
        layout.setContentsMargins(14, 16, 14, 14)
        layout.setSpacing(10)

        # Marka başlığı (logo + başlık)
        brand_row = QHBoxLayout()
        brand_row.setContentsMargins(0, 0, 0, 2)
        brand_row.setSpacing(10)

        if ICON_PNG_PATH.exists():
            logo_lbl = QLabel()
            logo_lbl.setFixedSize(32, 32)
            logo_lbl.setPixmap(
                QPixmap(str(ICON_PNG_PATH)).scaled(
                    32,
                    32,
                    Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.SmoothTransformation,
                )
            )
            brand_row.addWidget(logo_lbl)

        brand_box = QVBoxLayout()
        brand_box.setSpacing(1)
        brand_title = QLabel("Kâşif")
        brand_title.setObjectName("BrandTitle")
        brand_sub = QLabel("Yerel belge ve sohbet")
        brand_sub.setObjectName("BrandSubtitle")
        brand_box.addWidget(brand_title)
        brand_box.addWidget(brand_sub)
        brand_row.addLayout(brand_box, 1)
        layout.addLayout(brand_row)

        # Yeni sohbet düğmesi
        self._new_chat_btn = QPushButton("+  Yeni sohbet")
        self._new_chat_btn.setObjectName("NewChatButton")
        self._new_chat_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._new_chat_btn.clicked.connect(self.on_new_chat)
        layout.addWidget(self._new_chat_btn)

        # Sohbet geçmişi
        history_label = QLabel("Sohbet geçmişi")
        history_label.setObjectName("SidebarSectionTitle")
        layout.addWidget(history_label)

        self._history_list = QListWidget()
        self._history_list.setObjectName("ChatHistoryList")
        self._history_list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._history_list.itemClicked.connect(self._on_session_clicked)
        layout.addWidget(self._history_list, 3)

        divider = QFrame()
        divider.setObjectName("SidebarDivider")
        layout.addWidget(divider)

        # İndekslenen kaynaklar başlık + ayrı aksiyon satırı (sıkışmayı önler)
        self._sources_title = QLabel("İndekslenen kaynaklar")
        self._sources_title.setObjectName("SidebarSectionTitle")
        layout.addWidget(self._sources_title)

        src_actions = QHBoxLayout()
        src_actions.setContentsMargins(0, 0, 0, 2)
        src_actions.setSpacing(6)

        self._add_folder_btn = QPushButton("+ Klasör ekle")
        self._add_folder_btn.setObjectName("SidebarToolButton")
        self._add_folder_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._add_folder_btn.clicked.connect(self.on_add_directory)
        src_actions.addWidget(self._add_folder_btn, 1)

        self._add_file_btn = QPushButton("+ Dosya ekle")
        self._add_file_btn.setObjectName("SidebarToolButton")
        self._add_file_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._add_file_btn.clicked.connect(self.on_add_file)
        src_actions.addWidget(self._add_file_btn, 1)
        layout.addLayout(src_actions)

        self._source_list = QListWidget()
        self._source_list.setObjectName("SourcePathList")
        self._source_list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._source_list.setSelectionMode(QListWidget.SelectionMode.NoSelection)
        layout.addWidget(self._source_list, 4)

        # Alt indeksleme aksiyonları ve ilerleme çubuğu
        self._reindex_btn = QPushButton("Yeniden indeksle")
        self._reindex_btn.setObjectName("ReindexButton")
        self._reindex_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._reindex_btn.clicked.connect(self.on_start_indexing)
        layout.addWidget(self._reindex_btn)

        self._progress_bar = QProgressBar()
        self._progress_bar.setObjectName("IndexProgressBar")
        self._progress_bar.setTextVisible(False)
        self._progress_bar.setRange(0, 100)
        self._progress_bar.setValue(0)
        self._progress_bar.setVisible(False)
        layout.addWidget(self._progress_bar)

        self._sidebar_status = QLabel("Hazır")
        self._sidebar_status.setObjectName("SidebarStatusLabel")
        self._sidebar_status.setWordWrap(True)
        layout.addWidget(self._sidebar_status)

        return sidebar

    def _build_chat_area(self) -> QWidget:
        panel = QWidget()
        panel_layout = QVBoxLayout(panel)
        panel_layout.setContentsMargins(0, 0, 0, 0)
        panel_layout.setSpacing(0)

        # Üst bar
        top_bar = QWidget()
        top_bar.setObjectName("TopBar")
        top_bar.setFixedHeight(56)
        top_layout = QHBoxLayout(top_bar)
        top_layout.setContentsMargins(20, 8, 20, 8)
        top_layout.setSpacing(10)

        self._provider_combo = QComboBox()
        self._provider_combo.setObjectName("ProviderCombo")
        self._provider_combo.setMinimumWidth(185)
        self._provider_combo.currentIndexChanged.connect(self._on_provider_changed)
        top_layout.addWidget(self._provider_combo)

        self._model_combo = QComboBox()
        self._model_combo.setObjectName("ModelCombo")
        self._model_combo.setEditable(True)
        self._model_combo.setMinimumWidth(155)
        self._model_combo.currentTextChanged.connect(self._on_model_changed)
        top_layout.addWidget(self._model_combo)

        self._compare_toggle = QCheckBox("Token Karşılaştırma (w/wo Bilge)")
        self._compare_toggle.setObjectName("CompareToggle")
        self._compare_toggle.setChecked(self._settings.compare_bilge_tokens)
        self._compare_toggle.setCursor(Qt.CursorShape.PointingHandCursor)
        self._compare_toggle.setToolTip(
            "Açık olduğunda Bilge ile gönderilen gerçek veri tokenı, indeksteki tüm belgelerin toplam tokenıyla anında karşılaştırılır."
        )
        self._compare_toggle.toggled.connect(self._on_compare_toggled)
        top_layout.addWidget(self._compare_toggle)

        top_layout.addStretch(1)

        self._index_stat_pill = QLabel("İndeks okunuyor…")
        self._index_stat_pill.setObjectName("IndexStatPill")
        top_layout.addWidget(self._index_stat_pill)

        self._settings_btn = QPushButton("Ayarlar")
        self._settings_btn.setObjectName("SettingsButton")
        self._settings_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._settings_btn.clicked.connect(self.on_open_settings)
        top_layout.addWidget(self._settings_btn)

        panel_layout.addWidget(top_bar)

        # Orta kaydırılabilir sohbet alanı (tam 780px ortalanmış okuma sütunu)
        self._scroll_area = QScrollArea()
        self._scroll_area.setObjectName("ChatScrollArea")
        self._scroll_area.setWidgetResizable(True)
        self._scroll_area.setFrameShape(QFrame.Shape.NoFrame)
        self._scroll_area.verticalScrollBar().valueChanged.connect(self._on_scroll_moved)

        scroll_content = CenteredColumnWidget(
            max_width=780,
            min_side_margin=24,
            top_margin=18,
            bottom_margin=18,
        )
        scroll_content.setObjectName("ChatScrollContent")

        self._chat_column = QWidget()
        self._chat_column.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred
        )
        self._chat_layout = QVBoxLayout(self._chat_column)
        self._chat_layout.setContentsMargins(0, 0, 0, 0)
        self._chat_layout.setSpacing(14)
        self._chat_layout.addStretch(1)

        scroll_content.set_content_widget(self._chat_column)
        self._scroll_area.setWidget(scroll_content)
        panel_layout.addWidget(self._scroll_area, 1)

        # Alt mesaj yazma alanı (okuma sütunu ile birebir aynı 780px hizalama)
        composer_container = CenteredColumnWidget(
            max_width=780,
            min_side_margin=24,
            top_margin=6,
            bottom_margin=18,
        )
        composer_container.setObjectName("ComposerContainer")
        composer_container.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed
        )

        composer_sheet = QFrame()
        composer_sheet.setObjectName("ComposerSheet")
        composer_sheet.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed
        )
        sheet_layout = QVBoxLayout(composer_sheet)
        sheet_layout.setContentsMargins(14, 10, 12, 10)
        sheet_layout.setSpacing(8)

        self._composer_input = ComposerTextEdit()
        self._composer_input.submit_requested.connect(self.on_send_message)
        sheet_layout.addWidget(self._composer_input)

        footer_row = QHBoxLayout()
        footer_row.setContentsMargins(0, 0, 0, 0)
        footer_row.setSpacing(10)

        self._rag_toggle_btn = QPushButton("Belge bağlamı açık")
        self._rag_toggle_btn.setObjectName("RagToggleButton")
        self._rag_toggle_btn.setCheckable(True)
        self._rag_toggle_btn.setChecked(self._settings.rag_for_cli)
        self._rag_toggle_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._rag_toggle_btn.toggled.connect(self._on_rag_toggled)
        footer_row.addWidget(self._rag_toggle_btn)

        self._composer_status = QLabel("")
        self._composer_status.setObjectName("ComposerStatusLabel")
        footer_row.addWidget(self._composer_status, 1)

        self._send_btn = QPushButton("Gönder")
        self._send_btn.setObjectName("SendButton")
        self._send_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._send_btn.clicked.connect(self._on_send_or_stop)
        footer_row.addWidget(self._send_btn)

        sheet_layout.addLayout(footer_row)
        composer_container.set_content_widget(composer_sheet)
        panel_layout.addWidget(composer_container)

        return panel

    # ===== Sağlayıcı ve Model Yönetimi =====

    def _populate_providers(self) -> None:
        self._provider_combo.blockSignals(True)
        model = QStandardItemModel(self._provider_combo)
        infos = self._registry.list_infos()

        target_id = self._settings.active_provider
        selected_row = -1

        for idx, info in enumerate(infos):
            text = info.label if info.available else f"{info.label} (Kurulu değil)"
            item = QStandardItem(text)
            item.setData(info.id, Qt.ItemDataRole.UserRole)
            if not info.available:
                item.setEnabled(False)
                item.setToolTip(info.unavailable_reason)
            model.appendRow(item)
            if info.id == target_id and info.available:
                selected_row = idx

        if selected_row < 0:
            fallback_id = self._registry.first_available_id()
            for idx, info in enumerate(infos):
                if info.id == fallback_id:
                    selected_row = idx
                    self._settings.active_provider = fallback_id
                    break

        self._provider_combo.setModel(model)
        if selected_row >= 0:
            self._provider_combo.setCurrentIndex(selected_row)
        self._provider_combo.blockSignals(False)
        self._sync_model_and_rag_controls()

    def _current_provider_id(self) -> str:
        data = self._provider_combo.currentData(Qt.ItemDataRole.UserRole)
        return str(data) if data else "openai_compat"

    def _sync_model_and_rag_controls(self) -> None:
        provider_id = self._current_provider_id()
        info = self._registry.get(provider_id).info()

        self._model_combo.blockSignals(True)
        self._model_combo.clear()
        for model_name in info.models:
            self._model_combo.addItem(model_name)
        saved_model = self._settings.model_for_provider(provider_id)
        if saved_model:
            self._model_combo.setCurrentText(saved_model)
        elif info.default_model:
            self._model_combo.setCurrentText(info.default_model)
        self._model_combo.blockSignals(False)

        strict_suffix = " (Katı)" if self._settings.strict_rag else ""
        if info.kind == "api":
            self._rag_toggle_btn.blockSignals(True)
            self._rag_toggle_btn.setChecked(True)
            self._rag_toggle_btn.setEnabled(False)
            self._rag_toggle_btn.setText(f"Belge bağlamı aktif{strict_suffix}")
            self._rag_toggle_btn.setToolTip(
                "Yerel / OpenAI uyumlu API seçiliyken Kâşif her soruda önce index.db'den alakalı parçaları çeker."
            )
            self._rag_toggle_btn.blockSignals(False)
        else:
            self._rag_toggle_btn.blockSignals(True)
            self._rag_toggle_btn.setEnabled(True)
            self._rag_toggle_btn.setChecked(self._settings.rag_for_cli)
            self._rag_toggle_btn.setText(
                f"Belge bağlamı açık{strict_suffix}"
                if self._settings.rag_for_cli
                else "Belge bağlamı kapalı"
            )
            self._rag_toggle_btn.setToolTip(
                "Açık olduğunda CLI sağlayıcısına yerel indeksten getirilen ilgili belge parçaları eklenir."
            )
            self._rag_toggle_btn.blockSignals(False)

    def _on_provider_changed(self, _index: int) -> None:
        self._settings.active_provider = self._current_provider_id()
        save_chat_settings(self._settings, self._settings_path)
        self._sync_model_and_rag_controls()

    def _on_model_changed(self, text: str) -> None:
        provider_id = self._current_provider_id()
        self._settings.set_model_for_provider(provider_id, text)
        if provider_id == "openai_compat":
            self._registry.update_openai_config(self._settings.openai_config())
        save_chat_settings(self._settings, self._settings_path)

    def _on_rag_toggled(self, checked: bool) -> None:
        self._settings.rag_for_cli = checked
        strict_suffix = " (Katı)" if self._settings.strict_rag else ""
        self._rag_toggle_btn.setText(
            f"Belge bağlamı açık{strict_suffix}" if checked else "Belge bağlamı kapalı"
        )
        save_chat_settings(self._settings, self._settings_path)

    def _on_compare_toggled(self, checked: bool) -> None:
        self._settings.compare_bilge_tokens = checked
        save_chat_settings(self._settings, self._settings_path)

    def on_open_settings(self) -> None:
        dialog = SettingsDialog(
            self._settings,
            self._registry.list_infos(),
            config_path=self.config_path,
            db_path=self.config.index.db,
            parent=self,
        )
        if dialog.exec() != SettingsDialog.DialogCode.Accepted:
            return

        self._settings = dialog.updated_settings()
        save_chat_settings(self._settings, self._settings_path)
        self._registry.update_openai_config(self._settings.openai_config())
        self._sync_model_and_rag_controls()

    # ===== İndeks / Kaynak Yolları Yönetimi =====

    def _read_index_counts(self) -> tuple[int, int]:
        try:
            with IndexStore(self.config.index.db) as store:
                return store.count_files(), store.count_chunks()
        except Exception:
            return 0, 0

    def refresh_sources(self) -> None:
        try:
            self.config = load_config(self.config_path)
        except Exception as exc:
            self._sidebar_status.setText(f"Yapılandırma okunamadı: {exc}")
            return

        self._source_list.clear()
        folders = self.config.index.folders
        self._sources_title.setText(f"İndekslenen kaynaklar ({len(folders)})")

        for path in folders:
            item = QListWidgetItem(self._source_list)
            row = QWidget()
            row_layout = QHBoxLayout(row)
            row_layout.setContentsMargins(6, 4, 4, 4)
            row_layout.setSpacing(6)

            badge_text, badge_color = _path_badge(path)
            badge = QLabel(badge_text)
            badge.setStyleSheet(
                f"color: {badge_color}; font-size: 10.5px; font-weight: 600; min-width: 38px;"
            )
            row_layout.addWidget(badge)

            name_lbl = QLabel(path.name or str(path))
            name_lbl.setToolTip(str(path))
            name_lbl.setStyleSheet("color: #E2E8F0; font-size: 12px;")
            name_lbl.setSizePolicy(
                QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred
            )
            row_layout.addWidget(name_lbl, 1)

            del_btn = QPushButton("×")
            del_btn.setObjectName("SidebarRowDelete")
            del_btn.setFixedSize(22, 22)
            del_btn.setToolTip(f"Listeden kaldır: {path}")
            del_btn.setCursor(Qt.CursorShape.PointingHandCursor)
            del_btn.clicked.connect(lambda _=False, p=str(path): self._remove_source(p))
            row_layout.addWidget(del_btn)

            item.setSizeHint(row.sizeHint())
            self._source_list.setItemWidget(item, row)

        files_cnt, chunks_cnt = self._read_index_counts()
        self._index_stat_pill.setText(f"{files_cnt} dosya, {chunks_cnt} parça")
        if self._index_worker is None or not self._index_worker.isRunning():
            self._sidebar_status.setText(f"{len(folders)} kaynak yapılandırıldı")

        if self._active_session_id is None and not self._active_messages:
            self._update_welcome_counts(files_cnt, chunks_cnt)

    def on_add_directory(self) -> None:
        selected = QFileDialog.getExistingDirectory(self, "İndekslenecek Klasör Seç")
        if selected:
            self._add_source(selected)

    def on_add_file(self) -> None:
        selected, _ = QFileDialog.getOpenFileName(
            self,
            "İndekslenecek Dosya Seç",
            "",
            _FILE_DIALOG_FILTER,
        )
        if selected:
            self._add_source(selected)

    def _add_source(self, raw_path: str) -> None:
        try:
            added, _ = yol_ekle(raw_path, self.config_path)
        except Exception as exc:
            QMessageBox.critical(self, "Yol Eklenemedi", str(exc))
            return
        self.refresh_sources()
        name = Path(raw_path).name or raw_path
        self._sidebar_status.setText(
            f"Eklendi: {name}" if added else f"Zaten listede: {name}"
        )

    def _remove_source(self, raw_path: str) -> None:
        removed, _ = yol_cikar(raw_path, self.config_path)
        if removed:
            self.refresh_sources()
            self._sidebar_status.setText(
                "Kaynak kaldırıldı. Temizlemek için Yeniden indeksle'ye basın."
            )

    def on_start_indexing(self) -> None:
        if self._index_worker is not None and self._index_worker.isRunning():
            return

        self._set_indexing_busy(True, "İndeksleme başlatılıyor…")
        self._index_worker = IndexWorker(
            self.config_path, self._embedder_cache, parent=self
        )
        self._index_worker.status.connect(self._on_index_status)
        self._index_worker.progress.connect(self._on_index_progress)
        self._index_worker.finished_ok.connect(self._on_index_finished)
        self._index_worker.failed.connect(self._on_index_failed)
        self._index_worker.start()

    def _set_indexing_busy(self, busy: bool, message: str) -> None:
        self._add_folder_btn.setEnabled(not busy)
        self._add_file_btn.setEnabled(not busy)
        self._reindex_btn.setEnabled(not busy)
        self._progress_bar.setVisible(busy)
        if busy:
            self._progress_bar.setRange(0, 0)  # Dosya sayısı gelene kadar akış
        else:
            self._progress_bar.setRange(0, 100)
            self._progress_bar.setValue(0)
        self._sidebar_status.setText(message)

    def _on_index_status(self, text: str) -> None:
        self._sidebar_status.setText(text)

    def _on_index_progress(self, current: int, total: int, filename: str) -> None:
        self._progress_bar.setRange(0, max(1, total))
        self._progress_bar.setValue(min(current, total))
        self._sidebar_status.setText(f"İndeksleniyor ({current}/{total}): {filename}")

    def _on_index_finished(self, stats: IndexStats) -> None:
        summary = format_stats_summary(stats)
        self._set_indexing_busy(False, summary)
        self.refresh_sources()
        if stats.warnings:
            QMessageBox.warning(
                self,
                "İndeksleme Uyarıları",
                summary + "\n\nUyarılar:\n- " + "\n- ".join(stats.warnings),
            )

    def _on_index_failed(self, error_message: str) -> None:
        self._set_indexing_busy(False, f"Hata: {error_message}")
        QMessageBox.critical(self, "İndeksleme Hatası", error_message)

    # ===== Sohbet Geçmişi Yönetimi =====

    def refresh_sessions(self) -> None:
        self._history_list.clear()
        sessions = self._chat_store.list_sessions()
        for session in sessions:
            item = QListWidgetItem(self._history_list)
            item.setData(Qt.ItemDataRole.UserRole, session.id)

            row = QWidget()
            row_layout = QHBoxLayout(row)
            row_layout.setContentsMargins(8, 5, 4, 5)
            row_layout.setSpacing(6)

            title_lbl = QLabel(session.title)
            title_lbl.setStyleSheet("color: #EDF2F7; font-size: 12.5px;")
            title_lbl.setToolTip(session.title)
            title_lbl.setSizePolicy(
                QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred
            )
            row_layout.addWidget(title_lbl, 1)

            del_btn = QPushButton("×")
            del_btn.setObjectName("SidebarRowDelete")
            del_btn.setFixedSize(22, 22)
            del_btn.setToolTip("Sohbeti sil")
            del_btn.setCursor(Qt.CursorShape.PointingHandCursor)
            del_btn.clicked.connect(
                lambda _=False, sid=session.id: self._delete_session(sid)
            )
            row_layout.addWidget(del_btn)

            item.setSizeHint(row.sizeHint())
            self._history_list.setItemWidget(item, row)
            if session.id == self._active_session_id:
                self._history_list.setCurrentItem(item)

    def on_new_chat(self) -> None:
        if self._chat_worker is not None and self._chat_worker.isRunning():
            self._stop_generation()
        self._active_session_id = None
        self._active_messages = []
        self._history_list.clearSelection()
        self._show_welcome_state()
        self._composer_input.setFocus()

    def _on_session_clicked(self, item: QListWidgetItem) -> None:
        session_id = item.data(Qt.ItemDataRole.UserRole)
        if not isinstance(session_id, int):
            return
        if self._chat_worker is not None and self._chat_worker.isRunning():
            self._stop_generation()
        self._load_session(session_id)

    def _load_session(self, session_id: int) -> None:
        session: ChatSessionRecord | None = self._chat_store.get_session(session_id)
        if session is None:
            return
        self._active_session_id = session_id
        stored = self._chat_store.get_messages(session_id)
        self._active_messages = [
            ChatMessage(role=m.role, content=m.content)  # type: ignore[arg-type]
            for m in stored
            if m.role in ("user", "assistant")
        ]

        self._clear_chat_widgets()
        if not stored:
            self._show_welcome_state()
            return

        for msg in stored:
            if msg.role == "user":
                self._insert_chat_widget(UserMessageWidget(msg.content))
            elif msg.role == "assistant":
                self._insert_chat_widget(
                    AssistantMessageWidget(
                        msg.content,
                        sources=msg.sources,
                        usage=msg.usage,
                    )
                )
        self._scroll_to_bottom(force=True)

    def _delete_session(self, session_id: int) -> None:
        self._chat_store.delete_session(session_id)
        if self._active_session_id == session_id:
            self._active_session_id = None
            self._active_messages = []
            self._show_welcome_state()
        self.refresh_sessions()

    # ===== Sohbet Akışı ve Streaming =====

    def _clear_chat_widgets(self) -> None:
        while self._chat_layout.count() > 1:
            child = self._chat_layout.takeAt(0)
            widget = child.widget()
            if widget is not None:
                widget.hide()
                widget.setParent(None)
                widget.deleteLater()

    def _insert_chat_widget(self, widget: QWidget) -> None:
        self._chat_layout.insertWidget(self._chat_layout.count() - 1, widget)

    def _show_welcome_state(self) -> None:
        self._clear_chat_widgets()
        welcome = WelcomeWidget()
        files_cnt, chunks_cnt = self._read_index_counts()
        welcome.set_index_summary(files_cnt, chunks_cnt)
        welcome.prompt_selected.connect(self._use_starter_prompt)
        self._insert_chat_widget(welcome)

    def _update_welcome_counts(self, files_cnt: int, chunks_cnt: int) -> None:
        if self._chat_layout.count() >= 1:
            first = self._chat_layout.itemAt(0).widget()
            if isinstance(first, WelcomeWidget):
                first.set_index_summary(files_cnt, chunks_cnt)

    def _use_starter_prompt(self, text: str) -> None:
        self._composer_input.setPlainText(text)
        self.on_send_message()

    def _on_scroll_moved(self, value: int) -> None:
        bar = self._scroll_area.verticalScrollBar()
        self._auto_scroll = (bar.maximum() - value) < 60

    def _scroll_to_bottom(self, *, force: bool = False) -> None:
        if not force and not self._auto_scroll:
            return
        QTimer.singleShot(
            10,
            lambda: self._scroll_area.verticalScrollBar().setValue(
                self._scroll_area.verticalScrollBar().maximum()
            ),
        )

    def _on_send_or_stop(self) -> None:
        if self._chat_worker is not None and self._chat_worker.isRunning():
            self._stop_generation()
        else:
            self.on_send_message()

    def _set_generating(self, active: bool, status_text: str = "") -> None:
        self._composer_input.setReadOnly(active)
        self._provider_combo.setEnabled(not active)
        self._model_combo.setEnabled(not active)
        self._settings_btn.setEnabled(not active)
        if active:
            self._send_btn.setObjectName("StopButton")
            self._send_btn.setText("Durdur")
        else:
            self._send_btn.setObjectName("SendButton")
            self._send_btn.setText("Gönder")
        # QSS objectName değişimini hemen uygula
        self._send_btn.style().unpolish(self._send_btn)
        self._send_btn.style().polish(self._send_btn)
        self._composer_status.setText(status_text)

    def on_send_message(self) -> None:
        if self._chat_worker is not None and self._chat_worker.isRunning():
            return

        user_text = self._composer_input.toPlainText().strip()
        if not user_text:
            return

        provider_id = self._current_provider_id()
        provider = self._registry.get(provider_id)
        info = provider.info()
        if not info.available:
            QMessageBox.warning(
                self,
                "Sağlayıcı Kullanılamıyor",
                info.unavailable_reason or f"{info.label} bu sistemde kullanılamıyor.",
            )
            return

        model_name = self._model_combo.currentText().strip()

        # İlk mesajsa yeni sohbet oturumu aç ve karşılama ekranını temizle
        if self._active_session_id is None:
            session = self._chat_store.create_session(
                title=make_session_title(user_text),
                provider_id=provider_id,
                model=model_name,
            )
            self._active_session_id = session.id
            self._clear_chat_widgets()
            self.refresh_sessions()

        self._composer_input.clear()
        self._chat_store.add_message(self._active_session_id, "user", user_text)
        self._active_messages.append(ChatMessage(role="user", content=user_text))

        self._insert_chat_widget(UserMessageWidget(user_text))

        meta = info.label
        if model_name and model_name != "Varsayılan":
            meta = f"{info.label} ({model_name})"
        assistant_widget = AssistantMessageWidget(meta_label=meta, streaming=True)
        self._active_assistant_widget = assistant_widget
        self._insert_chat_widget(assistant_widget)
        self._scroll_to_bottom(force=True)

        use_rag = True if info.kind == "api" else self._rag_toggle_btn.isChecked()
        compare_on = self._compare_toggle.isChecked()
        messages_snapshot = filter_conversation_history(self._active_messages)
        self._set_generating(True, "Hazırlanıyor…")

        self._chat_worker = ChatWorker(
            provider=provider,
            messages=messages_snapshot,
            model=model_name,
            use_rag=use_rag,
            rag_top_k=self._settings.rag_top_k,
            rag_dynamic=self._settings.rag_dynamic,
            rag_min_score=self._settings.rag_min_score,
            strict_rag=self._settings.strict_rag,
            compare_bilge=compare_on,
            config_path=self.config_path,
            embedder_cache=self._embedder_cache,
            parent=self,
        )
        self._chat_worker.status_changed.connect(self._on_chat_status)
        self._chat_worker.sources_ready.connect(self._on_chat_sources)
        self._chat_worker.chunk_received.connect(self._on_chat_chunk)
        self._chat_worker.finished_ok.connect(self._on_chat_finished)
        self._chat_worker.failed.connect(self._on_chat_failed)
        self._chat_worker.start()

    def _stop_generation(self) -> None:
        if self._chat_worker is not None and self._chat_worker.isRunning():
            self._composer_status.setText("Durduruluyor…")
            self._chat_worker.stop()

    def _on_chat_status(self, status_text: str) -> None:
        self._composer_status.setText(status_text)
        if self._active_assistant_widget is not None:
            self._active_assistant_widget.set_status_hint(status_text)

    def _on_chat_sources(self, sources: list[SourceReference]) -> None:
        if self._active_assistant_widget is not None:
            self._active_assistant_widget.set_sources(sources)
            self._scroll_to_bottom()

    def _on_chat_chunk(self, delta: str) -> None:
        if self._active_assistant_widget is not None:
            self._active_assistant_widget.append_chunk(delta)
            self._scroll_to_bottom()

    def _on_chat_finished(
        self,
        full_text: str,
        sources: list[SourceReference],
        metrics: MessageTokenMetrics | None,
    ) -> None:
        assistant_widget = self._active_assistant_widget
        if assistant_widget is not None:
            assistant_widget.set_sources(sources)
            assistant_widget.finish(full_text)
            if full_text.strip() and metrics is not None:
                assistant_widget.set_token_metrics(metrics)

        if self._active_session_id is not None and full_text.strip():
            self._chat_store.add_message(
                self._active_session_id,
                "assistant",
                full_text,
                sources=sources,
                usage=metrics,
            )
            self._active_messages.append(
                ChatMessage(role="assistant", content=full_text)
            )
            self.refresh_sessions()

        self._active_assistant_widget = None
        self._set_generating(False, "")
        self._scroll_to_bottom()
        self._composer_input.setFocus()

    def _on_chat_failed(self, error_message: str) -> None:
        if self._active_assistant_widget is not None:
            self._active_assistant_widget.finish(error_text=error_message)
        self._active_assistant_widget = None
        self._set_generating(False, "Yanıt alınamadı.")
        self._scroll_to_bottom()
        self._composer_input.setFocus()
