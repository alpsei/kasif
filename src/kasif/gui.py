"""Kâşif için sade tkinter/ttk masaüstü klasör ve indeks yönetim arayüzü."""

from __future__ import annotations

import argparse
from pathlib import Path
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from kasif.config import (
    ensure_config_file,
    load_config,
    yol_cikar,
    yol_ekle,
)
from kasif.embed import BilgeEmbedder, Embedder
from kasif.indexer import IndexStats, sync_targets
from kasif.store import IndexStore

_FILE_DIALOG_TYPES = [
    (
        "Desteklenen Dosyalar",
        "*.md *.txt *.pdf *.docx *.py *.js *.jsx *.ts *.tsx *.c *.h *.cpp *.hpp *.cs",
    ),
    ("Belgeler", "*.md *.txt *.pdf *.docx"),
    ("Kod Dosyaları", "*.py *.js *.jsx *.ts *.tsx *.c *.h *.cpp *.hpp *.cs"),
    ("Tüm Dosyalar", "*.*"),
]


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


def _describe_path_type(path: Path) -> str:
    if not path.exists():
        return "Bulunamadı"
    if path.is_dir():
        return "Klasör"
    if path.is_file():
        return "Dosya"
    return "Diğer"


class KasifGuiApp:
    """kasif.toml yollarını yöneten ve arka planda indeksleme yapan tkinter arayüzü."""

    def __init__(self, root: tk.Tk, config_path: Path) -> None:
        self.root = root
        self.config_path = config_path.resolve()
        self._cached_embedder: Embedder | None = None
        self._cached_model_key: tuple[str, str, str] | None = None
        self._indexing = False

        self.root.title("Kâşif — Klasör ve İndeks Yöneticisi")
        self.root.geometry("760x460")
        self.root.minsize(620, 380)

        self._build_ui()
        self.refresh_list()

    def _build_ui(self) -> None:
        container = ttk.Frame(self.root, padding=14)
        container.pack(fill=tk.BOTH, expand=True)
        container.columnconfigure(0, weight=1)
        container.rowconfigure(1, weight=1)

        # Üst bilgi alanı
        info_frame = ttk.Frame(container)
        info_frame.grid(row=0, column=0, sticky="ew", pady=(0, 10))
        info_frame.columnconfigure(1, weight=1)

        ttk.Label(info_frame, text="Yapılandırma:", font=("", 9, "bold")).grid(
            row=0, column=0, sticky="w", padx=(0, 6)
        )
        self.cfg_label = ttk.Label(info_frame, text=str(self.config_path))
        self.cfg_label.grid(row=0, column=1, sticky="w")

        ttk.Label(info_frame, text="Model / DB:", font=("", 9, "bold")).grid(
            row=1, column=0, sticky="w", padx=(0, 6), pady=(4, 0)
        )
        self.meta_label = ttk.Label(info_frame, text="")
        self.meta_label.grid(row=1, column=1, sticky="w", pady=(4, 0))

        # Orta liste (Treeview + kaydırma çubuğu)
        list_frame = ttk.LabelFrame(
            container, text="İndekslenecek ve MCP Erişimine İzinli Yollar", padding=8
        )
        list_frame.grid(row=1, column=0, sticky="nsew")
        list_frame.columnconfigure(0, weight=1)
        list_frame.rowconfigure(0, weight=1)

        self.tree = ttk.Treeview(
            list_frame,
            columns=("tur", "yol"),
            show="headings",
            selectmode="extended",
        )
        self.tree.heading("tur", text="Tür")
        self.tree.heading("yol", text="Yol")
        self.tree.column("tur", width=95, minwidth=80, stretch=False, anchor="center")
        self.tree.column("yol", width=580, minwidth=300, stretch=True, anchor="w")
        self.tree.grid(row=0, column=0, sticky="nsew")

        scrollbar = ttk.Scrollbar(list_frame, orient=tk.VERTICAL, command=self.tree.yview)
        self.tree.configure(yscrollcommand=scrollbar.set)
        scrollbar.grid(row=0, column=1, sticky="ns")

        # Buton çubuğu
        btn_frame = ttk.Frame(container)
        btn_frame.grid(row=2, column=0, sticky="ew", pady=(10, 8))

        self.add_dir_btn = ttk.Button(
            btn_frame, text="Klasör Ekle", command=self.on_add_directory
        )
        self.add_dir_btn.pack(side=tk.LEFT, padx=(0, 6))

        self.add_file_btn = ttk.Button(
            btn_frame, text="Dosya Ekle", command=self.on_add_file
        )
        self.add_file_btn.pack(side=tk.LEFT, padx=(0, 6))

        self.remove_btn = ttk.Button(
            btn_frame, text="Seçiliyi Kaldır", command=self.on_remove_selected
        )
        self.remove_btn.pack(side=tk.LEFT, padx=(0, 6))

        self.index_btn = ttk.Button(
            btn_frame, text="İndeksle (Güncelle)", command=self.on_start_indexing
        )
        self.index_btn.pack(side=tk.RIGHT)

        self._action_buttons = (
            self.add_dir_btn,
            self.add_file_btn,
            self.remove_btn,
            self.index_btn,
        )

        # Alt durum çubuğu ve ilerleme göstergesi
        status_frame = ttk.Frame(container)
        status_frame.grid(row=3, column=0, sticky="ew")
        status_frame.columnconfigure(0, weight=1)

        self.status_var = tk.StringVar(value="Hazır.")
        self.status_label = ttk.Label(
            status_frame, textvariable=self.status_var, wraplength=580, justify=tk.LEFT
        )
        self.status_label.grid(row=0, column=0, sticky="w")

        self.progress = ttk.Progressbar(
            status_frame, mode="indeterminate", length=140
        )
        self.progress.grid(row=0, column=1, sticky="e", padx=(10, 0))

    def _set_busy(self, busy: bool, status_text: str | None = None) -> None:
        self._indexing = busy
        state = tk.DISABLED if busy else tk.NORMAL
        for btn in self._action_buttons:
            btn.configure(state=state)
        if busy:
            self.progress.start(12)
        else:
            self.progress.stop()
        if status_text is not None:
            self.status_var.set(status_text)

    def refresh_list(self) -> None:
        for item_id in self.tree.get_children():
            self.tree.delete(item_id)

        try:
            config = load_config(self.config_path)
        except Exception as exc:
            self.status_var.set(f"Yapılandırma okunamadı: {exc}")
            return

        self.meta_label.configure(
            text=f"{config.model.name} ({config.model.device}/{config.model.dtype})  |  {config.index.db}"
        )
        for path in config.index.folders:
            self.tree.insert("", tk.END, values=(_describe_path_type(path), str(path)))

    def on_add_directory(self) -> None:
        selected = filedialog.askdirectory(title="İndekslenecek Klasör Seç")
        if not selected:
            return
        self._add_path(selected)

    def on_add_file(self) -> None:
        selected = filedialog.askopenfilename(
            title="İndekslenecek Dosya Seç",
            filetypes=_FILE_DIALOG_TYPES,
        )
        if not selected:
            return
        self._add_path(selected)

    def _add_path(self, raw_path: str) -> None:
        try:
            added, _ = yol_ekle(raw_path, self.config_path)
        except Exception as exc:
            messagebox.showerror("Yol Eklenemedi", str(exc))
            self.status_var.set(f"Hata: {exc}")
            return

        self.refresh_list()
        if added:
            self.status_var.set(f"Eklendi: {raw_path}")
        else:
            self.status_var.set(f"Zaten listede: {raw_path}")

    def on_remove_selected(self) -> None:
        selected_ids = self.tree.selection()
        if not selected_ids:
            self.status_var.set("Kaldırmak için listeden en az bir yol seçin.")
            return

        removed_count = 0
        for item_id in selected_ids:
            values = self.tree.item(item_id, "values")
            if len(values) < 2:
                continue
            removed, _ = yol_cikar(values[1], self.config_path)
            if removed:
                removed_count += 1

        self.refresh_list()
        self.status_var.set(
            f"{removed_count} yol listeden kaldırıldı. Veritabanını temizlemek için 'İndeksle (Güncelle)' butonuna basın."
        )

    def on_start_indexing(self) -> None:
        if self._indexing:
            return
        self._set_busy(True, "Model yükleniyor / İndeksleniyor...")
        worker = threading.Thread(target=self._index_worker, daemon=True)
        worker.start()

    def _index_worker(self) -> None:
        try:
            config = load_config(self.config_path)
            model_key = (config.model.name, config.model.device, config.model.dtype)
            embedder = (
                self._cached_embedder
                if self._cached_model_key == model_key
                else None
            )
            stats, used_embedder = run_index_sync(
                self.config_path, embedder=embedder
            )
            self._cached_embedder = used_embedder
            self._cached_model_key = model_key
            summary = format_stats_summary(stats)
            self.root.after(0, self._on_index_success, summary, stats.warnings)
        except Exception as exc:
            self.root.after(0, self._on_index_error, str(exc))

    def _on_index_success(
        self, summary: str, warning_list: tuple[str, ...]
    ) -> None:
        self._set_busy(False, summary)
        self.refresh_list()
        if warning_list:
            messagebox.showwarning(
                "İndeksleme Uyarıları",
                summary + "\n\nUyarılar:\n- " + "\n- ".join(warning_list),
            )

    def _on_index_error(self, error_message: str) -> None:
        self._set_busy(False, f"İndeksleme hatası: {error_message}")
        messagebox.showerror("İndeksleme Hatası", error_message)


def main(argv: list[str] | None = None) -> None:
    """Kâşif masaüstü klasör ve indeks yönetimi arayüzünü başlatır."""
    parser = argparse.ArgumentParser(description="Kâşif masaüstü arayüzü")
    parser.add_argument(
        "--config",
        default="kasif.toml",
        help="kasif.toml yapılandırma dosyasının yolu",
    )
    args = parser.parse_args(argv)

    config_path = ensure_config_file(args.config)
    root = tk.Tk()
    KasifGuiApp(root, config_path)
    root.mainloop()


if __name__ == "__main__":  # pragma: no cover
    main()
