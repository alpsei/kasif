"""Kâşif MCP sunucusu: ara, getir ve guncelle araçları."""

from __future__ import annotations

import argparse
import base64
from pathlib import Path
import subprocess
import sys
from typing import Any, Callable

from mcp.server import MCPServer
from mcp.types import ImageContent, TextContent

from kasif import __version__
from kasif.chat_store import load_chat_settings
from kasif.chunkers.extra_docs import (
    read_csv_rows,
    read_html_blocks,
    read_pptx_slides,
    read_xlsx_rows,
)
from kasif.chunkers.pdf_docx import read_docx_paragraphs, read_pdf_pages
from kasif.config import KasifConfig, load_config
from kasif.embed import BilgeEmbedder, Embedder, FakeEmbedder
from kasif.indexer import (
    ara as search_index,
    search_images as search_image_index,
    sync_targets,
)
from kasif.models_manager import get_all_models_status
from kasif.ocr import ImageOCR
from kasif.store import IndexStore
from kasif.vision import GozcuVisionEmbedder, VisionEmbedder


def _truncate_text(text: str, max_chars: int) -> str:
    clean = " ".join(text.split())
    if len(clean) <= max_chars:
        return clean
    if max_chars <= 3:
        return clean[:max_chars]
    return clean[: max_chars - 3].rstrip() + "..."


class KasifService:
    """MCP araçlarının arkasındaki arama, okuma ve güncelleme servisi."""

    def __init__(
        self,
        config: KasifConfig,
        store: IndexStore,
        embedder: Embedder | None = None,
        *,
        embedder_factory: Callable[[], Embedder] | None = None,
        vision_embedder: VisionEmbedder | None = None,
        vision_embedder_factory: Callable[[], VisionEmbedder] | None = None,
        ocr: ImageOCR | None = None,
        config_path: str | Path | None = None,
    ) -> None:
        self.config = config
        self.store = store
        self.config_path = (
            Path(config_path).expanduser().resolve()
            if config_path is not None
            else Path("kasif.toml").resolve()
        )
        self._embedder = embedder
        self._embedder_factory = embedder_factory or self._default_embedder_factory
        self._vision_embedder = vision_embedder
        self._vision_embedder_factory = (
            vision_embedder_factory or self._default_vision_embedder_factory
        )
        self._ocr = ocr

    def _load_saved_model_paths(self) -> dict[str, str]:
        if str(self.config.index.db) == ":memory:":
            return {}
        settings_path = self.config.index.db.parent / "chat_settings.json"
        if not settings_path.exists():
            return {}
        return load_chat_settings(settings_path).model_paths

    def _default_embedder_factory(self) -> Embedder:
        return BilgeEmbedder(
            self.config.model.name,
            device=self.config.model.device,
            dtype=self.config.model.dtype,
            model_paths=self._load_saved_model_paths(),
        )

    def _default_vision_embedder_factory(self) -> VisionEmbedder:
        return GozcuVisionEmbedder(
            self.config.vision.adapter,
            vision_backbone=self.config.vision.vision_backbone,
            device=self.config.vision.device,
            dtype=self.config.vision.dtype,
            batch_size=self.config.vision.batch_size,
            model_paths=self._load_saved_model_paths(),
        )

    @property
    def embedder(self) -> Embedder:
        """Modeli ilk ihtiyaç anında (lazy) oluşturur ve önbelleğe alır."""
        if self._embedder is None:
            self._embedder = self._embedder_factory()
        return self._embedder

    @property
    def vision_embedder(self) -> VisionEmbedder:
        """Görsel adaptör modelini ilk ihtiyaç anında (lazy) oluşturur ve önbelleğe alır."""
        if self._vision_embedder is None:
            self._vision_embedder = self._vision_embedder_factory()
        return self._vision_embedder

    def ara(
        self,
        sorgu: str,
        k: int | None = None,
        tur: str | None = None,
    ) -> str:
        """Yerel indekste anlamsal arama yapar ve kısaltılmış sonuçları döndürür."""
        limit = self.config.search.default_k if k is None else k
        tur_filter = "hepsi" if tur is None else tur
        results = search_index(
            sorgu,
            self.store,
            self.embedder,
            tur=tur_filter,
            k=limit,
        )
        if not results:
            return "Eşleşen sonuç bulunamadı."

        max_chars = self.config.search.max_snippet_chars
        lines: list[str] = []
        for idx, item in enumerate(results, start=1):
            snippet = _truncate_text(item.text, max_chars)
            meta = f"skor: {item.score:.3f}, tür: {item.tur}"
            if item.image_ids:
                ids_text = ", ".join(str(img_id) for img_id in item.image_ids)
                meta += f", görsel: {len(item.image_ids)} adet (id: {ids_text})"
            lines.append(
                f"[{idx}] {item.path}:{item.start_line}-{item.end_line} "
                f"({meta})\n{snippet}"
            )
        return "\n\n".join(lines)

    def _resolve_allowed_file(self, dosya: str) -> Path:
        allowed_roots = [folder.resolve() for folder in self.config.index.folders]
        raw_path = Path(dosya).expanduser()

        candidates: list[Path] = []
        if raw_path.is_absolute():
            candidates.append(raw_path.resolve())
        else:
            for root in allowed_roots:
                if root.is_file():
                    if root.name == raw_path.name and str(raw_path) == root.name:
                        candidates.append(root)
                else:
                    candidates.append((root / raw_path).resolve())

        for candidate in candidates:
            is_allowed = any(
                candidate == root or (root.is_dir() and candidate.is_relative_to(root))
                for root in allowed_roots
            )
            if is_allowed and (candidate.exists() or raw_path.is_absolute()):
                return candidate

        raise PermissionError(
            "Erişim reddedildi: dosya yalnızca yapılandırılmış klasörler içinden okunabilir."
        )

    def _read_text_range(self, target: Path, baslangic: int, bitis: int) -> str:
        suffix = target.suffix.lower()
        if suffix == ".pdf":
            return read_pdf_pages(target, baslangic, bitis)
        if suffix == ".docx":
            return read_docx_paragraphs(target, baslangic, bitis)
        if suffix == ".csv":
            return read_csv_rows(target, baslangic, bitis)
        if suffix == ".xlsx":
            return read_xlsx_rows(target, baslangic, bitis)
        if suffix in (".html", ".htm"):
            return read_html_blocks(target, baslangic, bitis)
        if suffix == ".pptx":
            return read_pptx_slides(target, baslangic, bitis)

        all_lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
        selected = all_lines[baslangic - 1 : bitis]
        if not selected:
            return f"{target}: belirtilen satır aralığında içerik yok."

        numbered = [
            f"{line_no}: {content}"
            for line_no, content in enumerate(selected, start=baslangic)
        ]
        return f"{target} (satır {baslangic}-{baslangic + len(selected) - 1}):\n" + "\n".join(
            numbered
        )

    def getir(
        self,
        dosya: str,
        baslangic: int,
        bitis: int,
        *,
        gorsel_dahil: bool = False,
    ) -> str | list[TextContent | ImageContent]:
        """İzinli klasörlerdeki dosyanın aralığını ve istenirse gömülü görsellerini okur."""
        if baslangic < 1 or bitis < baslangic:
            raise ValueError(
                "Geçersiz satır aralığı: baslangic >= 1 ve bitis >= baslangic olmalıdır."
            )

        target = self._resolve_allowed_file(dosya)
        if not target.exists():
            raise FileNotFoundError(f"Dosya bulunamadı: {target}")
        if not target.is_file():
            raise IsADirectoryError(f"Belirtilen yol bir dosya değil: {target}")

        text_output = self._read_text_range(target, baslangic, bitis)
        if not gorsel_dahil:
            return text_output

        blocks: list[TextContent | ImageContent] = [
            TextContent(type="text", text=text_output)
        ]
        images = self.store.get_images_for_range(str(target.resolve()), baslangic, bitis)
        for img in images:
            img_file = Path(img.image_path)
            if not img_file.exists():
                continue
            encoded = base64.b64encode(img_file.read_bytes()).decode("ascii")
            blocks.append(
                ImageContent(
                    type="image",
                    data=encoded,
                    mime_type=img.mime_type,
                )
            )
        return blocks

    def search_images(self, sorgu: str, k: int | None = None) -> str:
        """Türkçe sorguyla indekslenmiş yerel görsellerde anlamsal arama yapar."""
        limit = self.config.search.default_k if k is None else k
        if limit <= 0:
            raise ValueError("k pozitif bir tam sayı olmalıdır.")
        results = search_image_index(
            sorgu,
            self.store,
            self.embedder,
            self.vision_embedder,
            k=limit,
        )
        if not results:
            return "Eşleşen görsel bulunamadı."

        lines: list[str] = []
        for idx, item in enumerate(results, start=1):
            pct = max(0.0, min(1.0, item.score)) * 100.0
            display_target = (
                f"{item.source_pdf} (Sayfa {item.page_number})"
                if item.source_pdf and item.page_number
                else (item.source_pdf or item.path)
            )
            line = (
                f"[{idx}] {display_target} "
                f"(skor: {item.score:.3f} / %{pct:.1f}, kaynak: {item.match_source}, "
                f"boyut: {item.width}x{item.height})"
            )
            if item.ocr_snippet:
                line += f"\n    OCR: {item.ocr_snippet}"
            lines.append(line)
        return "\n".join(lines)

    def _active_vision_embedder_for_sync(self) -> VisionEmbedder | None:
        if (
            self._vision_embedder is not None
            or self._vision_embedder_factory != self._default_vision_embedder_factory
        ):
            return self.vision_embedder
        # Testlerde FakeEmbedder enjekte edildiyse gerçek GPU SigLIP modelini tetikleme
        if isinstance(self._embedder, FakeEmbedder):
            return None
        status = get_all_models_status(
            model_paths=self._load_saved_model_paths(),
            config=self.config,
        )
        if status.get("vision_ready", False):
            return self.vision_embedder
        return None

    def guncelle(self) -> str:
        """Yapılandırılmış klasör/dosya yollarını tarar, değişenleri indeksler ve silinenleri temizler."""
        stats = sync_targets(
            self.config.index.folders,
            self.store,
            self.embedder,
            min_words=self.config.chunk.min_words,
            max_words=self.config.chunk.max_words,
            overlap_words=self.config.chunk.overlap_words,
            vision_embedder=self._active_vision_embedder_for_sync(),
            ocr=self._ocr,
        )

        summary = (
            f"Güncelleme tamamlandı: {stats.added} eklendi, {stats.updated} güncellendi, "
            f"{stats.unchanged} değişmedi, {stats.deleted} silindi, {stats.chunks_indexed} parça indekslendi"
        )
        if stats.images_extracted > 0:
            summary += f", {stats.images_extracted} görsel çıkarıldı"
        if stats.images_indexed > 0:
            summary += f", {stats.images_indexed} görsel indekslendi"
        if stats.images_ocr_updated > 0:
            summary += f", {stats.images_ocr_updated} görsel OCR ile güncellendi"
        if stats.skipped > 0:
            summary += f", {stats.skipped} öğe atlandı"
        summary += "."
        if stats.warnings:
            summary += "\nUyarılar:\n- " + "\n- ".join(stats.warnings)
        return summary

    def gui_ac(self) -> str:
        """Aktif kasif.toml ile masaüstü yönetim penceresini arka planda başlatır."""
        cmd = [
            sys.executable,
            "-m",
            "kasif.gui",
            "--config",
            str(self.config_path),
        ]
        popen_kwargs: dict[str, Any] = {
            "stdin": subprocess.DEVNULL,
            "stdout": subprocess.DEVNULL,
            "stderr": subprocess.DEVNULL,
            "close_fds": True,
        }
        if sys.platform == "win32":
            create_no_window = getattr(subprocess, "CREATE_NO_WINDOW", 0)
            if create_no_window:
                popen_kwargs["creationflags"] = create_no_window

        subprocess.Popen(cmd, **popen_kwargs)
        return (
            "Kâşif masaüstü arayüzü açıldı. "
            "Klasör/dosya ekleme ve indeksleme işlemlerini pencereden yapabilirsiniz."
        )


def create_server(service: KasifService) -> MCPServer:
    """MCPServer örneğini ara, getir, guncelle ve gui_ac araçlarıyla oluşturur."""
    mcp = MCPServer(
        name="kasif",
        version=__version__,
        description="Türkçe belgeler ve kod tabanları için yerel anlamsal arama.",
    )

    @mcp.tool(description="Yerel indekste Türkçe anlamsal arama yapar.")
    def ara(sorgu: str, k: int = 5, tur: str | None = None) -> str:
        return service.ara(sorgu=sorgu, k=k, tur=tur)

    @mcp.tool(
        description="İzinli klasördeki dosyadan aralık okur; istenirse gömülü görselleri ekler."
    )
    def getir(
        dosya: str,
        baslangic: int,
        bitis: int,
        gorsel_dahil: bool = False,
    ) -> str | list[TextContent | ImageContent]:
        return service.getir(
            dosya=dosya,
            baslangic=baslangic,
            bitis=bitis,
            gorsel_dahil=gorsel_dahil,
        )

    @mcp.tool(description="Türkçe sorguyla indekslenmiş yerel görsellerde anlamsal arama yapar.")
    def search_images(sorgu: str, k: int = 5) -> str:
        return service.search_images(sorgu=sorgu, k=k)

    @mcp.tool(description="Değişen dosyaları indeksler, silinenleri temizler.")
    def guncelle() -> str:
        return service.guncelle()

    @mcp.tool(description="Kâşif masaüstü klasör ve indeks yönetim penceresini açar.")
    def gui_ac() -> str:
        return service.gui_ac()

    @mcp.prompt(
        name="kasif-gui",
        description="Kâşif masaüstü klasör ve indeks yönetim penceresini açar.",
    )
    def kasif_gui_prompt() -> str:
        return (
            "Doğrudan `gui_ac` aracını çağır ve kullanıcıya Kâşif masaüstü "
            "arayüzünün açıldığını tek cümleyle bildir."
        )

    return mcp


def main(argv: list[str] | None = None) -> None:
    """MCP sunucusunu stdio üzerinden başlatır."""
    parser = argparse.ArgumentParser(description="Kâşif MCP sunucusu")
    parser.add_argument(
        "--config",
        default=None,
        help="kasif.toml yapılandırma dosyasının yolu",
    )
    args = parser.parse_args(argv)

    config_path = args.config or "kasif.toml"
    config = load_config(config_path)
    with IndexStore(config.index.db) as store:
        service = KasifService(
            config=config,
            store=store,
            config_path=config_path,
        )
        server = create_server(service)
        server.run(transport="stdio")


if __name__ == "__main__":  # pragma: no cover
    main()
