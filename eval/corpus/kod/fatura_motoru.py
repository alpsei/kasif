"""Fatura hesaplama, gecikme faizi ve kupon doğrulama motoru."""

from __future__ import annotations

from datetime import date


def kdv_hesapla(matrah: float, kdv_orani: float = 0.20) -> tuple[float, float]:
    """Verilen vergi hariç tutar üzerinden KDV tutarını ve genel toplamı döndürür."""
    if matrah < 0 or kdv_orani < 0:
        raise ValueError("Matrah ve KDV oranı negatif olamaz.")
    kdv_tutari = round(matrah * kdv_orani, 2)
    genel_toplam = round(matrah + kdv_tutari, 2)
    return kdv_tutari, genel_toplam


def gecikme_faizi_uygula(
    ana_para: float,
    vade_tarihi: date,
    odeme_tarihi: date,
    aylik_oran: float = 0.045,
) -> float:
    """Vadesi geçmiş faturalarda gün bazlı gecikme zammı hesaplar."""
    geciken_gun = (odeme_tarihi - vade_tarihi).days
    if geciken_gun <= 0:
        return 0.0
    gunluk_oran = aylik_oran / 30.0
    return round(ana_para * gunluk_oran * geciken_gun, 2)


def indirim_kuponu_dogrula(
    kod: str,
    sepet_tutari: float,
    aktif_kuponlar: dict[str, dict[str, float]],
) -> float:
    """Kampanya kuponunun geçerliliğini ve alt limitini kontrol edip indirim tutarını verir."""
    temiz_kod = kod.strip().upper()
    kayit = aktif_kuponlar.get(temiz_kod)
    if kayit is None:
        return 0.0
    alt_limit = kayit.get("alt_limit", 0.0)
    if sepet_tutari < alt_limit:
        return 0.0
    oran = kayit.get("oran", 0.0)
    return round(sepet_tutari * oran, 2)


def e_fatura_xml_olustur(fatura_no: str, alici_vkn: str, toplam: float) -> str:
    """Basitleştirilmiş UBL-TR uyumlu e-fatura XML taslağı üretir."""
    return (
        "<Invoice>"
        f"<ID>{fatura_no}</ID>"
        f"<AccountingCustomerParty><VKN>{alici_vkn}</VKN></AccountingCustomerParty>"
        f"<PayableAmount currencyID='TRY'>{toplam:.2f}</PayableAmount>"
        "</Invoice>"
    )
