"""Kâşif masaüstü tasarım tokenları, QSS stil katmanı ve Markdown HTML dönüştürücüsü."""

from __future__ import annotations

import html
from pathlib import Path
import re

ASSETS_DIR = Path(__file__).resolve().parent / "assets"
ICON_SVG_PATH = ASSETS_DIR / "kasif_icon.svg"
ICON_PNG_PATH = ASSETS_DIR / "kasif_icon.png"
ICON_ICO_PATH = ASSETS_DIR / "kasif_icon.ico"
CHECK_WHITE_SVG_PATH = ASSETS_DIR / "check_white.svg"


def load_app_icon():
    """Kâşif uygulama logosunu çoklu boyutlu QIcon olarak yükler."""
    from PySide6.QtGui import QIcon

    icon = QIcon()
    for path in (ICON_ICO_PATH, ICON_PNG_PATH, ICON_SVG_PATH):
        if path.exists():
            icon.addFile(str(path))
    return icon

# İki tonlu Arşiv Arduvazı + Berrak Kâğıt renk sistemi
TOKENS = {
    "sidebar_bg": "#16212B",
    "sidebar_surface": "#1E2C39",
    "sidebar_hover": "#263848",
    "sidebar_active": "#2B4457",
    "sidebar_border": "#243544",
    "sidebar_text": "#EDF2F7",
    "sidebar_muted": "#92A6B6",
    "canvas_bg": "#F8F9FA",
    "sheet_bg": "#FFFFFF",
    "subtle_surface": "#EFF3F6",
    "ink": "#141C24",
    "ink_secondary": "#4A5866",
    "ink_muted": "#6B7A89",
    "border": "#DCE2E8",
    "border_strong": "#C3CED8",
    "accent": "#1D5B79",
    "accent_hover": "#174B64",
    "accent_soft": "#E6F0F5",
    "accent_soft_border": "#C5DCE8",
    "danger": "#B91C1C",
    "danger_hover": "#991B1B",
    "warning": "#B45309",
    "warning_soft": "#FEF3C7",
    "success": "#166534",
}

_MARKDOWN_CSS = """
<style>
body {
    font-family: "Segoe UI Variable Text", "Segoe UI", sans-serif;
    font-size: 14px;
    line-height: 1.62;
    color: #141C24;
    margin: 0;
    padding: 0;
}
p {
    margin-top: 0px;
    margin-bottom: 9px;
}
h1, h2, h3, h4 {
    font-family: "Segoe UI Variable Display", "Segoe UI", sans-serif;
    color: #0F172A;
    font-weight: 600;
    margin-top: 14px;
    margin-bottom: 6px;
}
h1 { font-size: 18px; }
h2 { font-size: 16px; }
h3 { font-size: 15px; }
h4 { font-size: 14px; }
ul, ol {
    margin-top: 4px;
    margin-bottom: 10px;
    padding-left: 20px;
}
li {
    margin-bottom: 4px;
}
code {
    font-family: "Cascadia Code", "Consolas", monospace;
    font-size: 12.5px;
    background-color: #EDF2F6;
    color: #163A4D;
    padding: 1px 4px;
}
pre {
    font-family: "Cascadia Code", "Consolas", monospace;
    font-size: 12.5px;
    background-color: #EEF3F7;
    color: #141C24;
    border-left: 3px solid #1D5B79;
    padding: 10px 12px;
    margin-top: 8px;
    margin-bottom: 10px;
    white-space: pre-wrap;
}
blockquote {
    border-left: 3px solid #1D5B79;
    margin: 8px 0px;
    padding: 4px 12px;
    color: #4A5866;
    background-color: #F1F5F8;
}
table {
    border-collapse: collapse;
    margin-top: 8px;
    margin-bottom: 10px;
    width: 100%;
}
th, td {
    border: 1px solid #DCE2E8;
    padding: 6px 10px;
    text-align: left;
}
th {
    background-color: #EEF3F7;
    font-weight: 600;
}
a {
    color: #1D5B79;
    text-decoration: underline;
}
hr {
    border: none;
    border-top: 1px solid #DCE2E8;
    margin: 12px 0px;
}
</style>
"""

_MD_PARSER = None


_ALLOWED_LINK_SCHEMES = ("http://", "https://", "mailto:", "file://")
_BLOCKED_LINK_SCHEMES = ("javascript:", "vbscript:", "data:")


def _validate_markdown_link(url: str) -> bool:
    lowered = url.strip().lower()
    if not lowered:
        return False
    if lowered.startswith(_BLOCKED_LINK_SCHEMES):
        return False
    if lowered.startswith(_ALLOWED_LINK_SCHEMES):
        return True
    # Şema içermeyen göreli/çapa bağlantılara izin ver
    return ":" not in lowered.split("/", 1)[0]


def _get_md_parser():
    global _MD_PARSER
    if _MD_PARSER is not None:
        return _MD_PARSER
    try:
        from markdown_it import MarkdownIt

        parser = MarkdownIt("commonmark", {"breaks": True, "html": False})
        parser.validateLink = _validate_markdown_link
        parser.enable("table")
        parser.enable("strikethrough")
        _MD_PARSER = parser
    except ImportError:
        _MD_PARSER = False
    return _MD_PARSER


def render_markdown_html(markdown_text: str) -> str:
    """Markdown metnini Qt RichText uyumlu, tipografik HTML belgesine çevirir."""
    if not markdown_text:
        return f"<html><head>{_MARKDOWN_CSS}</head><body></body></html>"

    parser = _get_md_parser()
    if parser:
        body_html = parser.render(markdown_text)
    else:
        escaped = html.escape(markdown_text)
        escaped = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", escaped)
        escaped = re.sub(r"`([^`]+)`", r"<code>\1</code>", escaped)
        body_html = "<p>" + escaped.replace("\n\n", "</p><p>").replace("\n", "<br>") + "</p>"

    return f"<html><head>{_MARKDOWN_CSS}</head><body>{body_html}</body></html>"


def build_stylesheet() -> str:
    """Kâşif masaüstü uygulaması için kapsamlı, Windows koyu/açık tema bağımsız QSS stil tablosu."""
    t = TOKENS
    check_svg_url = CHECK_WHITE_SVG_PATH.resolve().as_posix()
    return f"""
    QMainWindow {{
        background-color: {t["canvas_bg"]};
        color: #1E293B;
        font-family: "Segoe UI Variable Text", "Segoe UI", sans-serif;
        font-size: 13px;
    }}

    QDialog, QMessageBox {{
        background-color: {t["canvas_bg"]};
        color: #1E293B;
        font-family: "Segoe UI Variable Text", "Segoe UI", sans-serif;
        font-size: 13px;
    }}

    QDialog QLabel, QMessageBox QLabel {{
        color: #1E293B;
        background-color: transparent;
    }}

    QDialog QLabel:disabled {{
        color: #94A3B8;
    }}

    QCheckBox {{
        color: #1E293B;
        background-color: transparent;
        spacing: 8px;
        font-size: 13px;
    }}
    QCheckBox:disabled {{
        color: #94A3B8;
    }}
    QCheckBox::indicator {{
        width: 16px;
        height: 16px;
        border-radius: 4px;
        border: 1.5px solid #94A3B8;
        background-color: #FFFFFF;
    }}
    QCheckBox::indicator:hover {{
        border-color: {t["accent"]};
    }}
    QCheckBox::indicator:checked {{
        background-color: {t["accent"]};
        border-color: {t["accent"]};
        image: url("{check_svg_url}");
    }}
    QCheckBox::indicator:disabled {{
        background-color: #F1F5F9;
        border-color: #CBD5E1;
    }}

    QSplitter::handle {{
        background-color: {t["sidebar_border"]};
        width: 1px;
    }}

    /* ===== Sol Panel (Derin Çivit Arşiv Rayı) ===== */
    QWidget#Sidebar {{
        background-color: {t["sidebar_bg"]};
        color: {t["sidebar_text"]};
    }}

    QLabel#BrandTitle {{
        color: #FFFFFF;
        font-family: "Segoe UI Variable Display", "Segoe UI", sans-serif;
        font-size: 20px;
        font-weight: 600;
        padding: 0px;
    }}

    QLabel#BrandSubtitle {{
        color: {t["sidebar_muted"]};
        font-size: 12px;
        padding: 0px;
    }}

    QLabel#SidebarSectionTitle {{
        color: {t["sidebar_muted"]};
        font-size: 12px;
        font-weight: 600;
        padding: 2px 0px;
    }}

    QPushButton#NewChatButton {{
        background-color: {t["accent"]};
        color: #FFFFFF;
        border: none;
        border-radius: 8px;
        padding: 9px 14px;
        font-size: 13px;
        font-weight: 600;
        text-align: left;
    }}
    QPushButton#NewChatButton:hover {{
        background-color: #236B8E;
    }}
    QPushButton#NewChatButton:pressed {{
        background-color: {t["accent_hover"]};
    }}

    QPushButton#SidebarToolButton {{
        background-color: {t["sidebar_surface"]};
        color: {t["sidebar_text"]};
        border: 1px solid {t["sidebar_border"]};
        border-radius: 6px;
        padding: 4px 9px;
        font-size: 12px;
        font-weight: 500;
    }}
    QPushButton#SidebarToolButton:hover {{
        background-color: {t["sidebar_hover"]};
        border-color: #344B5E;
    }}
    QPushButton#SidebarToolButton:disabled {{
        color: #5E7385;
        background-color: #1A2631;
    }}

    QPushButton#ReindexButton {{
        background-color: {t["sidebar_surface"]};
        color: #FFFFFF;
        border: 1px solid #304659;
        border-radius: 8px;
        padding: 8px 12px;
        font-size: 12.5px;
        font-weight: 600;
    }}
    QPushButton#ReindexButton:hover {{
        background-color: {t["sidebar_hover"]};
        border-color: #42617A;
    }}
    QPushButton#ReindexButton:disabled {{
        color: #6B8092;
        border-color: {t["sidebar_border"]};
    }}

    QListWidget#ChatHistoryList, QListWidget#SourcePathList {{
        background-color: transparent;
        border: none;
        outline: none;
        color: {t["sidebar_text"]};
    }}
    QListWidget#ChatHistoryList::item {{
        border-radius: 7px;
        padding: 2px 4px;
        margin: 1px 0px;
    }}
    QListWidget#ChatHistoryList::item:hover {{
        background-color: {t["sidebar_surface"]};
    }}
    QListWidget#ChatHistoryList::item:selected {{
        background-color: {t["sidebar_active"]};
    }}
    QListWidget#SourcePathList::item {{
        border-radius: 6px;
        padding: 1px 2px;
        margin: 1px 0px;
    }}
    QListWidget#SourcePathList::item:hover {{
        background-color: {t["sidebar_surface"]};
    }}

    QPushButton#SidebarRowDelete {{
        background-color: transparent;
        color: {t["sidebar_muted"]};
        border: none;
        border-radius: 4px;
        font-size: 13px;
        font-weight: 600;
        padding: 0px 4px;
    }}
    QPushButton#SidebarRowDelete:hover {{
        background-color: #3B2229;
        color: #FCA5A5;
    }}

    QLabel#SidebarStatusLabel {{
        color: {t["sidebar_muted"]};
        font-size: 11.5px;
    }}

    QProgressBar#IndexProgressBar {{
        background-color: {t["sidebar_surface"]};
        border: none;
        border-radius: 3px;
        max-height: 6px;
        min-height: 6px;
    }}
    QProgressBar#IndexProgressBar::chunk {{
        background-color: #469AC2;
        border-radius: 3px;
    }}

    QFrame#SidebarDivider {{
        background-color: {t["sidebar_border"]};
        max-height: 1px;
        min-height: 1px;
        border: none;
    }}

    /* ===== Üst Bar (Ana Sohbet Alanı) ===== */
    QWidget#TopBar {{
        background-color: {t["sheet_bg"]};
        border-bottom: 1px solid {t["border"]};
    }}

    QComboBox#ProviderCombo, QComboBox#ModelCombo {{
        background-color: {t["canvas_bg"]};
        color: {t["ink"]};
        border: 1px solid {t["border"]};
        border-radius: 7px;
        padding: 5px 10px;
        font-size: 12.5px;
        font-weight: 500;
        min-height: 24px;
    }}
    QComboBox#ProviderCombo:hover, QComboBox#ModelCombo:hover {{
        border-color: {t["border_strong"]};
        background-color: #FFFFFF;
    }}
    QComboBox#ProviderCombo::drop-down, QComboBox#ModelCombo::drop-down {{
        subcontrol-origin: padding;
        subcontrol-position: top right;
        width: 24px;
        border: none;
        border-left: 1px solid {t["border"]};
        border-top-right-radius: 6px;
        border-bottom-right-radius: 6px;
        background-color: {t["subtle_surface"]};
    }}
    QComboBox QAbstractItemView {{
        background-color: #FFFFFF;
        color: {t["ink"]};
        border: 1px solid {t["border_strong"]};
        selection-background-color: {t["accent_soft"]};
        selection-color: {t["ink"]};
        outline: none;
        padding: 4px;
    }}
    QComboBox QAbstractItemView::item:disabled {{
        color: #9AA5B1;
    }}

    QLabel#IndexStatPill {{
        background-color: {t["subtle_surface"]};
        color: {t["ink_secondary"]};
        border: 1px solid {t["border"]};
        border-radius: 12px;
        padding: 4px 10px;
        font-size: 12px;
    }}

    QCheckBox#CompareToggle {{
        color: {t["ink_secondary"]};
        font-size: 12px;
        font-weight: 500;
        spacing: 6px;
        padding: 4px 8px;
        border-radius: 6px;
    }}
    QCheckBox#CompareToggle:hover {{
        background-color: {t["subtle_surface"]};
        color: {t["ink"]};
    }}
    QCheckBox#CompareToggle:checked {{
        color: {t["accent"]};
    }}

    QLabel#TokenUsageFooter {{
        color: #8492A0;
        font-size: 11px;
        padding-top: 2px;
    }}

    QPushButton#SettingsButton {{
        background-color: {t["sheet_bg"]};
        color: {t["ink"]};
        border: 1px solid {t["border"]};
        border-radius: 7px;
        padding: 6px 13px;
        font-size: 12.5px;
        font-weight: 500;
    }}
    QPushButton#SettingsButton:hover {{
        background-color: {t["subtle_surface"]};
        border-color: {t["border_strong"]};
    }}

    /* ===== Sohbet Akış Alanı ===== */
    QScrollArea#ChatScrollArea {{
        background-color: {t["canvas_bg"]};
        border: none;
    }}
    QWidget#ChatScrollContent {{
        background-color: {t["canvas_bg"]};
    }}

    QFrame#UserBubble {{
        background-color: {t["accent_soft"]};
        border: 1px solid {t["accent_soft_border"]};
        border-top-left-radius: 14px;
        border-top-right-radius: 14px;
        border-bottom-left-radius: 14px;
        border-bottom-right-radius: 4px;
    }}
    QLabel#UserMessageText {{
        color: {t["ink"]};
        font-size: 14px;
        line-height: 1.5;
    }}

    QLabel#AssistantLabel {{
        color: {t["accent"]};
        font-size: 12.5px;
        font-weight: 600;
    }}
    QLabel#AssistantMetaLabel {{
        color: {t["ink_muted"]};
        font-size: 11.5px;
    }}

    QTextBrowser#MarkdownBody {{
        background-color: transparent;
        border: none;
        color: {t["ink"]};
        selection-background-color: #C7DFEC;
    }}

    /* ===== Açılır/Kapanır Kaynak Çekmecesi ===== */
    QFrame#SourceDrawerFrame {{
        background-color: {t["sheet_bg"]};
        border: 1px solid {t["border"]};
        border-radius: 9px;
    }}

    QPushButton#SourceToggleButton {{
        background-color: transparent;
        color: {t["accent"]};
        border: none;
        padding: 7px 11px;
        text-align: left;
        font-size: 12.5px;
        font-weight: 600;
    }}
    QPushButton#SourceToggleButton:hover {{
        background-color: #F3F7FA;
        border-radius: 8px;
    }}

    QFrame#SourceItemRow {{
        background-color: transparent;
        border-top: 1px solid #E9EEF2;
    }}

    QPushButton#SourceFileLink {{
        background-color: transparent;
        color: {t["ink"]};
        border: none;
        padding: 0px;
        font-size: 12.5px;
        font-weight: 600;
        text-align: left;
    }}
    QPushButton#SourceFileLink:hover {{
        color: {t["accent"]};
        text-decoration: underline;
    }}

    QLabel#SourceBadge {{
        background-color: {t["subtle_surface"]};
        color: {t["ink_secondary"]};
        border-radius: 5px;
        padding: 2px 7px;
        font-size: 11px;
        font-weight: 500;
    }}

    QLabel#SourceScoreBadge {{
        background-color: {t["accent_soft"]};
        color: {t["accent"]};
        border-radius: 5px;
        padding: 2px 7px;
        font-size: 11px;
        font-weight: 600;
    }}

    QLabel#SourceSnippet {{
        color: {t["ink_secondary"]};
        font-size: 12px;
    }}

    QPushButton#QuietCopyButton {{
        background-color: transparent;
        color: {t["ink_muted"]};
        border: none;
        border-radius: 5px;
        padding: 3px 8px;
        font-size: 11.5px;
    }}
    QPushButton#QuietCopyButton:hover {{
        background-color: {t["subtle_surface"]};
        color: {t["ink"]};
    }}

    /* ===== Boş Durum / Karşılama ===== */
    QLabel#WelcomeTitle {{
        font-family: "Segoe UI Variable Display", "Segoe UI", sans-serif;
        font-size: 26px;
        font-weight: 600;
        color: {t["ink"]};
    }}
    QLabel#WelcomeSubtitle {{
        font-size: 14px;
        color: {t["ink_secondary"]};
    }}
    QPushButton#StarterPromptButton {{
        background-color: {t["sheet_bg"]};
        color: {t["ink"]};
        border: 1px solid {t["border"]};
        border-radius: 9px;
        padding: 11px 14px;
        font-size: 13px;
        text-align: left;
    }}
    QPushButton#StarterPromptButton:hover {{
        background-color: #F3F8FB;
        border-color: {t["accent"]};
        color: {t["accent"]};
    }}

    /* ===== Mesaj Yazma Alanı (Composer) ===== */
    QWidget#ComposerContainer {{
        background-color: {t["canvas_bg"]};
    }}
    QFrame#ComposerSheet {{
        background-color: {t["sheet_bg"]};
        border: 1px solid {t["border_strong"]};
        border-radius: 12px;
    }}
    QPlainTextEdit#ComposerInput {{
        background-color: transparent;
        border: none;
        color: {t["ink"]};
        font-size: 14px;
        padding: 4px 2px;
    }}

    QPushButton#RagToggleButton {{
        background-color: {t["subtle_surface"]};
        color: {t["ink_secondary"]};
        border: 1px solid {t["border"]};
        border-radius: 11px;
        padding: 3px 10px;
        font-size: 11.5px;
        font-weight: 500;
    }}
    QPushButton#RagToggleButton:checked {{
        background-color: {t["accent_soft"]};
        color: {t["accent"]};
        border-color: {t["accent_soft_border"]};
    }}

    QLabel#ComposerStatusLabel {{
        color: {t["ink_muted"]};
        font-size: 12px;
    }}

    QPushButton#SendButton {{
        background-color: {t["accent"]};
        color: #FFFFFF;
        border: none;
        border-radius: 8px;
        padding: 7px 18px;
        font-size: 13px;
        font-weight: 600;
    }}
    QPushButton#SendButton:hover {{
        background-color: {t["accent_hover"]};
    }}
    QPushButton#SendButton:disabled {{
        background-color: #B4C5D1;
        color: #F8FAFC;
    }}

    QPushButton#StopButton {{
        background-color: {t["danger"]};
        color: #FFFFFF;
        border: none;
        border-radius: 8px;
        padding: 7px 18px;
        font-size: 13px;
        font-weight: 600;
    }}
    QPushButton#StopButton:hover {{
        background-color: {t["danger_hover"]};
    }}

    /* ===== Ayarlar Penceresi ===== */
    QDialog#SettingsDialog {{
        background-color: {t["canvas_bg"]};
        color: #1E293B;
    }}
    QDialog#SettingsDialog QGroupBox {{
        background-color: {t["sheet_bg"]};
        border: 1px solid {t["border"]};
        border-radius: 9px;
        margin-top: 12px;
        padding: 14px 14px 12px 14px;
        font-weight: 600;
        color: #1E293B;
    }}
    QDialog#SettingsDialog QGroupBox::title {{
        subcontrol-origin: margin;
        left: 12px;
        padding: 0 5px;
        color: {t["accent"]};
    }}
    QDialog#SettingsDialog QLabel {{
        color: #1E293B;
        background-color: transparent;
        font-weight: 400;
    }}
    QDialog#SettingsDialog QLabel#AssistantMetaLabel {{
        color: #52606D;
        font-size: 11.5px;
    }}
    QDialog#SettingsDialog QLabel:disabled {{
        color: #94A3B8;
    }}
    QDialog#SettingsDialog QCheckBox {{
        color: #1E293B;
        background-color: transparent;
        spacing: 8px;
        font-size: 13px;
        font-weight: 400;
    }}
    QSpinBox:disabled, QDoubleSpinBox:disabled {{
        background-color: #F1F5F9;
        color: #94A3B8;
        border-color: #E2E8F0;
    }}
    QLineEdit, QDialog#SettingsDialog QComboBox {{
        background-color: #FFFFFF;
        color: {t["ink"]};
        border: 1px solid {t["border_strong"]};
        border-radius: 6px;
        padding: 6px 9px;
        font-size: 13px;
    }}
    QSpinBox, QDoubleSpinBox {{
        background-color: #FFFFFF;
        color: {t["ink"]};
        border: 1px solid {t["border_strong"]};
        border-radius: 6px;
        padding: 5px 8px;
        font-size: 13px;
        min-height: 20px;
    }}
    QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QDialog#SettingsDialog QComboBox:focus {{
        border-color: {t["accent"]};
    }}
    QSpinBox::up-button, QDoubleSpinBox::up-button {{
        subcontrol-origin: border;
        subcontrol-position: top right;
        width: 20px;
        border-left: 1px solid {t["border"]};
        border-bottom: 1px solid {t["border"]};
        border-top-right-radius: 5px;
        background-color: {t["subtle_surface"]};
    }}
    QSpinBox::down-button, QDoubleSpinBox::down-button {{
        subcontrol-origin: border;
        subcontrol-position: bottom right;
        width: 20px;
        border-left: 1px solid {t["border"]};
        border-bottom-right-radius: 5px;
        background-color: {t["subtle_surface"]};
    }}
    QSpinBox::up-button:hover, QDoubleSpinBox::up-button:hover,
    QSpinBox::down-button:hover, QDoubleSpinBox::down-button:hover {{
        background-color: #E2E9F0;
    }}
    QDialog#SettingsDialog QComboBox::drop-down {{
        subcontrol-origin: padding;
        subcontrol-position: top right;
        width: 24px;
        border: none;
        border-left: 1px solid {t["border"]};
        background-color: {t["subtle_surface"]};
    }}

    /* ===== İnce Kaydırma Çubukları ===== */
    QScrollBar:vertical {{
        background: transparent;
        width: 8px;
        margin: 2px 0px;
    }}
    QScrollBar::handle:vertical {{
        background: #B8C4CF;
        border-radius: 4px;
        min-height: 28px;
    }}
    QScrollBar::handle:vertical:hover {{
        background: #94A6B5;
    }}
    QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{
        height: 0px;
    }}
    """
