# Kâşif Türkçe Değerlendirme Raporu (Faz 6)

## Ortam ve Veri Seti
- **Model:** `BILGEM-AI/Bilge-embedding-1B` (yerel kopya)
- **Cihaz / dtype / boyut:** `cuda` / `torch.bfloat16` / `2048`
- **Model yükleme süresi:** 24.23 sn
- **İndeksleme:** 11 dosya, 33 parça (2.23 sn)
- **Soru sayısı:** 24 (14 belge, 10 kod)

## 1. Arama Doğruluğu ve Hız (Varsayılan `float16` Depolama)

| Kategori | Soru Sayısı | Recall@1 | Recall@5 | Ort. Sorgu Süresi |
| --- | ---: | ---: | ---: | ---: |
| **Genel (Tümü)** | 24 | **95.8%** (23/24) | **100.0%** (24/24) | 71.4 ms |
| Belge (`tur="belge"`) | 14 | 92.9% (13/14) | 100.0% (14/14) | 70.0 ms |
| Kod (`tur="kod"`) | 10 | 100.0% (10/10) | 100.0% (10/10) | 73.4 ms |

## 2. `float16` vs `float32` Kıyaslaması

| Depolama Biçimi | Recall@1 | Recall@5 | Veritabanı Boyutu | Maks. Skor Farkı |
| --- | ---: | ---: | ---: | ---: |
| `float16` (Kâşif varsayılan) | 95.8% | 100.0% | 192.0 KB | ±0.00126 |
| `float32` (Referans) | 95.8% | 100.0% | 304.0 KB | 0.00000 |

> Veritabanı boyutu `float16` ile **%36.8** daha küçüktür (304.0 KB → 192.0 KB).

## 3. Token / Bağlam Tasarrufu Kıyaslaması

Her soru için tüm korpusun doğrudan MCP istemcisine gönderilmesi yerine `ara(k=3)` + en iyi eşleşen parça için `getir()` akışının ürettiği metin boyutu:

| Yöntem | Ortalama Karakter | Yaklaşık Token (~4 kar./tok) | Azalma |
| --- | ---: | ---: | ---: |
| Kâşif'siz (tüm korpusu okuma) | 15,268 | ~3,817 | — |
| Kâşif'li (`ara(k=3)` + `getir(top-1)`) | 1,793 | ~448 | **%88.3** |

## 4. Soru Bazlı Sonuçlar (`float16`)

| ID | Tür | R@1 | R@5 | Skor | Süre | Beklenen | İlk Eşleşme |
| --- | --- | :---: | :---: | ---: | ---: | --- | --- |
| S01 | belge | EVET | EVET | 0.529 | 81.7 ms | `belgeler/kira_sozlesmesi_rehberi.md` | `belgeler/kira_sozlesmesi_rehberi.md` |
| S02 | belge | EVET | EVET | 0.421 | 58.7 ms | `belgeler/kira_sozlesmesi_rehberi.md` | `belgeler/kira_sozlesmesi_rehberi.md` |
| S03 | belge | EVET | EVET | 0.549 | 56.5 ms | `belgeler/kira_sozlesmesi_rehberi.md` | `belgeler/kira_sozlesmesi_rehberi.md` |
| S04 | belge | EVET | EVET | 0.408 | 75.4 ms | `belgeler/kira_sozlesmesi_rehberi.md` | `belgeler/kira_sozlesmesi_rehberi.md` |
| S05 | belge | EVET | EVET | 0.496 | 71.6 ms | `belgeler/is_hukuku_el_kitabi.md` | `belgeler/is_hukuku_el_kitabi.md` |
| S06 | belge | EVET | EVET | 0.489 | 61.7 ms | `belgeler/is_hukuku_el_kitabi.md` | `belgeler/is_hukuku_el_kitabi.md` |
| S07 | belge | EVET | EVET | 0.494 | 56.4 ms | `belgeler/is_hukuku_el_kitabi.md` | `belgeler/is_hukuku_el_kitabi.md` |
| S08 | belge | EVET | EVET | 0.472 | 63.9 ms | `belgeler/is_hukuku_el_kitabi.md` | `belgeler/is_hukuku_el_kitabi.md` |
| S09 | belge | EVET | EVET | 0.454 | 120.0 ms | `belgeler/kvkk_uyum_notlari.txt` | `belgeler/kvkk_uyum_notlari.txt` |
| S10 | belge | HAYIR | EVET | 0.413 | 49.8 ms | `belgeler/kvkk_uyum_notlari.txt` | `belgeler/fatura_ve_vergi_ozeti.md` |
| S11 | belge | EVET | EVET | 0.532 | 73.0 ms | `belgeler/fatura_ve_vergi_ozeti.md` | `belgeler/fatura_ve_vergi_ozeti.md` |
| S12 | belge | EVET | EVET | 0.557 | 63.5 ms | `belgeler/fatura_ve_vergi_ozeti.md` | `belgeler/fatura_ve_vergi_ozeti.md` |
| S13 | belge | EVET | EVET | 0.400 | 81.4 ms | `belgeler/hasta_haklari_yonergesi.txt` | `belgeler/hasta_haklari_yonergesi.txt` |
| S14 | belge | EVET | EVET | 0.640 | 66.0 ms | `belgeler/sirket_uzaktan_calisma_politikasi.docx` | `belgeler/sirket_uzaktan_calisma_politikasi.docx` |
| S15 | kod | EVET | EVET | 0.505 | 81.9 ms | `kod/fatura_motoru.py` | `kod/fatura_motoru.py` |
| S16 | kod | EVET | EVET | 0.436 | 70.9 ms | `kod/fatura_motoru.py` | `kod/fatura_motoru.py` |
| S17 | kod | EVET | EVET | 0.483 | 80.8 ms | `kod/oturum_guvenligi.py` | `kod/oturum_guvenligi.py` |
| S18 | kod | EVET | EVET | 0.394 | 72.9 ms | `kod/oturum_guvenligi.py` | `kod/oturum_guvenligi.py` |
| S19 | kod | EVET | EVET | 0.401 | 69.6 ms | `kod/oturum_guvenligi.py` | `kod/oturum_guvenligi.py` |
| S20 | kod | EVET | EVET | 0.402 | 72.3 ms | `kod/belge_izleyici.py` | `kod/belge_izleyici.py` |
| S21 | kod | EVET | EVET | 0.561 | 62.7 ms | `kod/belge_izleyici.py` | `kod/belge_izleyici.py` |
| S22 | kod | EVET | EVET | 0.607 | 85.1 ms | `kod/bildirim_istemcisi.js` | `kod/bildirim_istemcisi.js` |
| S23 | kod | EVET | EVET | 0.558 | 61.4 ms | `kod/bildirim_istemcisi.js` | `kod/bildirim_istemcisi.js` |
| S24 | kod | EVET | EVET | 0.502 | 75.9 ms | `kod/arama_arayuzu.ts` | `kod/arama_arayuzu.ts` |
