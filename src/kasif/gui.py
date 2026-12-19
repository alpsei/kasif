"""Kâşif yerel masaüstü Sohbet ve İndeks Yöneticisi giriş noktası (PySide6)."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

from kasif.config import ensure_config_file, load_config
from kasif.embed import BilgeEmbedder, Embedder
from kasif.indexer import IndexStats, sync_targets
from kasif.store import IndexStore


def format_stats_summary(stats: IndexStats) -> str:
    """İndeksleme sonucunu kullanıcıya gösterilecek kısa Türkçe özete çevirir."""
    summary = (
        f"Tamamlandı: {stats.added} eklendi, {stats.updated} güncellendi, "
        f"{stats.unchanged} değişmedi, {stats.deleted} silindi, "
        f"{stats.chunks_indexed} parça indekslendi"
    )
    if stats.images_extracted > 0:
        summary += f", {stats.images_extracted} görsel çıkarıldı"
    if stats.images_indexed > 0:
        summary += f", {stats.images_indexed} görsel indekslendi"
    if stats.images_ocr_updated > 0:
        summary += f", {stats.images_ocr_updated} görsel OCR ile güncellendi"
    if stats.skipped > 0:
        summary += f", {stats.skipped} öğe atlandı"
    return summary + "."


def run_index_sync(
    config_path: str | Path,
    *,
    embedder: Embedder | None = None,
) -> tuple[IndexStats, Embedder]:
    """kasif.toml ayarlarını okuyarak tüm yolları veritabanıyla senkronize eder."""
    config = load_config(config_path)
    active_embedder: Embedder = embedder or BilgeEmbedder(
        config.model.name,
        device=config.model.device,
        dtype=config.model.dtype,
    )
    with IndexStore(config.index.db) as store:
        stats = sync_targets(
            config.index.folders,
            store,
            active_embedder,
            min_words=config.chunk.min_words,
            max_words=config.chunk.max_words,
            overlap_words=config.chunk.overlap_words,
        )
    return stats, active_embedder


def _set_windows_app_user_model_id() -> None:
    """Windows görev çubuğunda Python yerine Kâşif logosunun görünmesini sağlar."""
    if sys.platform != "win32":
        return
    try:
        import ctypes

        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("kasif.desktop.app")
    except Exception:
        pass


def main(argv: list[str] | None = None) -> None:
    """Kâşif PySide6 masaüstü Sohbet ve İndeks Yöneticisi uygulamasını başlatır."""
    parser = argparse.ArgumentParser(
        description="Kâşif yerel masaüstü Sohbet ve İndeks Yöneticisi"
    )
    parser.add_argument(
        "--config",
        default="kasif.toml",
        help="kasif.toml yapılandırma dosyasının yolu",
    )
    args = parser.parse_args(argv)

    try:
        from PySide6.QtWidgets import QApplication
    except ImportError as exc:
        raise SystemExit(
            "Kâşif masaüstü arayüzü için PySide6 gereklidir: `pip install PySide6-Essentials`"
        ) from exc

    from kasif.ui.main_window import KasifMainWindow
    from kasif.ui.theme import build_stylesheet, load_app_icon

    _set_windows_app_user_model_id()
    config_path = ensure_config_file(args.config)
    app = QApplication(sys.argv[:1])
    app.setApplicationName("Kâşif")
    app.setOrganizationName("Kasif")
    app.setStyleSheet(build_stylesheet())
    app.setWindowIcon(load_app_icon())

    window = KasifMainWindow(config_path)
    window.show()
    raise SystemExit(app.exec())


if __name__ == "__main__":  # pragma: no cover
    main()
