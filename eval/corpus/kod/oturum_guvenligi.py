"""Kullanıcı parolası özetleme, hız sınırı ve klasör erişim güvenliği."""

from __future__ import annotations

import hashlib
import hmac
from pathlib import Path
import secrets
import time


def parola_ozetle(parola: str, tuz: bytes | None = None) -> tuple[str, str]:
    """Parolayı PBKDF2-HMAC-SHA256 ile 200.000 turda güvenli biçimde özetler."""
    kullanilan_tuz = tuz if tuz is not None else secrets.token_bytes(16)
    ozet = hashlib.pbkdf2_hmac(
        "sha256",
        parola.encode("utf-8"),
        kullanilan_tuz,
        200_000,
    )
    return kullanilan_tuz.hex(), ozet.hex()


def parola_dogrula(parola: str, tuz_hex: str, beklenen_ozet_hex: str) -> bool:
    """Zamanlama saldırılarına karşı sabit süreli karşılaştırma ile parola doğrular."""
    _, hesaplanan = parola_ozetle(parola, tuz=bytes.fromhex(tuz_hex))
    return hmac.compare_digest(hesaplanan, beklenen_ozet_hex)


def hiz_siniri_kontrol_et(
    istek_zamanlari: list[float],
    *,
    pencere_saniye: float = 60.0,
    maksimum_istek: int = 30,
) -> bool:
    """Kayan zaman penceresi içinde gelen istek sayısının limiti aşıp aşmadığını kontrol eder."""
    simdi = time.monotonic()
    guncel = [t for t in istek_zamanlari if simdi - t <= pencere_saniye]
    istek_zamanlari[:] = guncel
    if len(guncel) >= maksimum_istek:
        return False
    istek_zamanlari.append(simdi)
    return True


def izinli_klasor_dogrula(hedef_yol: str | Path, izinli_kokler: list[Path]) -> Path:
    """Dizin atlama (../) saldırılarını önlemek için dosyanın izinli kök içinde olduğunu doğrular."""
    cozulmus = Path(hedef_yol).expanduser().resolve()
    for kok in izinli_kokler:
        if cozulmus.is_relative_to(kok.resolve()):
            return cozulmus
    raise PermissionError(f"Yetkisiz dosya erişimi engellendi: {cozulmus}")
