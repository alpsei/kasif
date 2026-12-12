"""Dosya değişiklik takibi, eski yedek temizliği ve Türkçe metin normalizasyonu."""

from __future__ import annotations

import hashlib
from pathlib import Path
import time


def dosya_parmak_izi_al(dosya_yolu: Path) -> str:
    """Dosya içeriğinin SHA-256 parmak izini bloklar halinde okuyarak hesaplar."""
    hasher = hashlib.sha256()
    with dosya_yolu.open("rb") as f:
        for parca in iter(lambda: f.read(65536), b""):
            hasher.update(parca)
    return hasher.hexdigest()


def eski_yedekleri_temizle(yedek_klasoru: Path, saklama_gunu: int = 14) -> list[Path]:
    """Belirtilen günden daha eski arşiv yedek dosyalarını diskten siler."""
    esik_zaman = time.time() - (saklama_gunu * 86400)
    silinenler: list[Path] = []
    for dosya in yedek_klasoru.glob("*.bak"):
        if dosya.is_file() and dosya.stat().st_mtime < esik_zaman:
            dosya.unlink()
            silinenler.append(dosya)
    return silinenler


def turkce_kucuk_harfe_cevir(metin: str) -> str:
    """Türkçe I/İ harflerini bozmadan metni küçük harfe dönüştürür."""
    return metin.replace("I", "ı").replace("İ", "i").lower()
