"""Hafif yerel CPU OCR katmanı (rapidocr-onnxruntime, tembel yüklemeli)."""

from __future__ import annotations

from pathlib import Path
import threading
from typing import Any, Callable, Protocol, runtime_checkable

import numpy as np


@runtime_checkable
class ImageOCR(Protocol):
    """Tek bir görselden metin çıkaran arayüz."""

    def extract_text(self, image_path: str | Path) -> str:
        """Görseldeki metni çıkarır; metin yoksa veya hata oluşursa '' döndürür."""
        ...


def _pil_to_bgr_array(pil_image: Any) -> np.ndarray:
    """PIL görselini EXIF yönü korunmuş BGR numpy dizisine çevirir."""
    from PIL import ImageOps

    rgb = ImageOps.exif_transpose(pil_image).convert("RGB")
    return np.asarray(rgb, dtype=np.uint8)[..., ::-1].copy()


def _load_image_for_ocr(path: Path) -> np.ndarray:
    """Windows Unicode yollarında sorun yaşamamak için Pillow ile açıp BGR numpy dizisine çevirir."""
    from PIL import Image

    with Image.open(path) as raw_img:
        return _pil_to_bgr_array(raw_img)


def _parse_rapidocr_result(
    raw_result: Any, *, min_confidence: float = 0.5
) -> str:
    """RapidOCR çıktısından güven eşiğini geçen metin satırlarını temizce birleştirir."""
    if raw_result is None:
        return ""

    # RapidOCR(img) -> (result_list, elapse) veya doğrudan result_list dönebilir
    items = raw_result[0] if isinstance(raw_result, tuple) else raw_result
    if not items:
        return ""

    lines: list[str] = []
    for entry in items:
        if not isinstance(entry, (list, tuple)) or len(entry) < 2:
            continue
        text = str(entry[1]).strip()
        if not text:
            continue
        if len(entry) >= 3 and entry[2] is not None:
            try:
                conf = float(entry[2])
            except (TypeError, ValueError):
                conf = 1.0
            if conf < min_confidence:
                continue
        lines.append(text)

    return " ".join(" ".join(lines).split())


class RapidImageOCR:
    """CPU üzerinde çalışan, tembel yüklemeli RapidOCR sarmalayıcısı (0 MB VRAM)."""

    def __init__(
        self,
        *,
        min_confidence: float = 0.5,
        _engine_factory: Callable[[], Any] | None = None,
        _image_loader: Callable[[Path], Any] | None = None,
    ) -> None:
        self.min_confidence = float(min_confidence)
        self._engine_factory = _engine_factory
        self._image_loader = _image_loader or _load_image_for_ocr
        self._engine: Any | None = None
        self._unavailable: bool = False
        self._lock = threading.Lock()

    @property
    def is_loaded(self) -> bool:
        return self._engine is not None

    def _get_engine(self) -> Any | None:
        if self._engine is not None:
            return self._engine
        if self._unavailable:
            return None

        with self._lock:
            if self._engine is not None:
                return self._engine
            if self._unavailable:
                return None

            if self._engine_factory is not None:
                try:
                    self._engine = self._engine_factory()
                    return self._engine
                except Exception:
                    self._unavailable = True
                    return None

            try:
                from rapidocr_onnxruntime import RapidOCR

                self._engine = RapidOCR()
                return self._engine
            except Exception:
                self._unavailable = True
                return None

    def extract_text(self, image_path: str | Path) -> str:
        """Görselden CPU OCR ile metin çıkarır; hata/boş görsel durumunda güvenle '' döner."""
        path = Path(image_path)
        if not path.exists() or not path.is_file():
            return ""

        engine = self._get_engine()
        if engine is None:
            return ""

        try:
            image_input = self._image_loader(path)
            raw_result = engine(image_input)
            return _parse_rapidocr_result(
                raw_result, min_confidence=self.min_confidence
            )
        except Exception:
            return ""

    def extract_text_from_pil(self, pil_image: Any, *, hint: str = "") -> str:
        """Bellek içi PIL görselinden CPU OCR ile metin çıkarır; hata durumunda '' döner."""
        _ = hint
        if pil_image is None:
            return ""

        engine = self._get_engine()
        if engine is None:
            return ""

        try:
            bgr = _pil_to_bgr_array(pil_image)
            raw_result = engine(bgr)
            return _parse_rapidocr_result(
                raw_result, min_confidence=self.min_confidence
            )
        except Exception:
            return ""


class FakeImageOCR:
    """Testler için harita veya geri çağrı tabanlı deterministik sahte OCR."""

    def __init__(
        self,
        mapping: dict[str, str] | None = None,
        *,
        resolver: Callable[[Path], str] | None = None,
    ) -> None:
        self.mapping = mapping or {}
        self.resolver = resolver
        self.calls: list[Path] = []

    def extract_text(self, image_path: str | Path) -> str:
        path = Path(image_path)
        self.calls.append(path)
        if self.resolver is not None:
            return self.resolver(path)
        for key in (str(path.resolve()), str(path), path.name, path.stem):
            if key in self.mapping:
                return self.mapping[key]
        return ""

    def extract_text_from_pil(self, pil_image: Any, *, hint: str = "") -> str:
        _ = pil_image
        if hint:
            self.calls.append(Path(hint))
            parts = [p.strip() for p in hint.split("|") if p.strip()]
            for candidate in (hint, *parts):
                if candidate in self.mapping:
                    return self.mapping[candidate]
            for key, val in self.mapping.items():
                if key and any(key in candidate for candidate in parts):
                    return val
        return ""


_DEFAULT_OCR: RapidImageOCR | None = None
_DEFAULT_OCR_LOCK = threading.Lock()


def get_default_ocr() -> RapidImageOCR:
    """Paylaşımlı tembel RapidImageOCR örneğini döndürür."""
    global _DEFAULT_OCR
    if _DEFAULT_OCR is None:
        with _DEFAULT_OCR_LOCK:
            if _DEFAULT_OCR is None:
                _DEFAULT_OCR = RapidImageOCR()
    return _DEFAULT_OCR


def extract_image_text(
    image_path: str | Path,
    *,
    ocr: ImageOCR | None = None,
) -> str:
    """Tek bir görselden metin çıkaran kolaylık fonksiyonu."""
    engine = ocr or get_default_ocr()
    return engine.extract_text(image_path)
