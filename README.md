# Kâşif

Türkçe belgeleri ve kod tabanlarını yerelde indeksleyip **TÜBİTAK BİLGEM `Bilge-embedding-1B`** modeliyle anlamsal olarak arayan, **Claude Code**, **agy**, **Cursor** ve diğer MCP istemcilerine bağlanan açık kaynaklı MCP sunucusu.

> **Built with Bilge** (*Bilge ile geliştirilmiştir*) — [bilge.gov.tr/license](https://bilge.gov.tr/license).
> Kâşif bağımsız bir açık kaynak projesidir; resmi bir TÜBİTAK BİLGEM ürünü değildir.

![Kâşif Canlı A/B Performans ve Maliyet Kıyaslaması](docs/benchmark.png)

---

## Neden Kâşif?

- **Anlam bazlı Türkçe arama:** *"Ev sahibi kiraya en fazla ne kadar zam yapabilir?"* gibi metinde kelimesi kelimesine geçmeyen sorularda klasik `grep` yerine doğru bölümü bulur.
- **Büyük token ve maliyet tasarrufu:** İndeksleme ve arama tamamen makinenizde (SQLite + numpy) yapılır. MCP istemcisi 75 sayfalık PDF'in veya tüm reponun tamamını okumak yerine yalnızca `ara()` ile bulunan ilgili parçaları `getir()` üzerinden okur.
- **Belgeler ve kod tek çatı altında:**
  - **Belgeler:** `.md`, `.txt`, `.pdf` (sayfa bazlı + anlamlı gömülü görseller), `.docx` (başlık, paragraf, Markdown tablo ve gömülü görseller).
  - **Kod:** `.py`, `.js`/`.jsx`, `.ts`/`.tsx`, `.c`/`.h`, `.cpp`/`.hpp`, `.cs` (tamamen çevrimdışı `tree-sitter` AST ile fonksiyon/sınıf sınırları).
- **Güvenli erişim sınırı:** MCP sunucusu `kasif.toml` üzerinde **salt okunur** kalır ve yalnızca sizin izin verdiğiniz klasör/dosyaları okuyabilir. Klasör ekleme/çıkarma yetkisi yalnızca sizin açtığınız masaüstü arayüzündedir (`kasif-gui`).

> **Gizlilik notu:** Kâşif'in kendisi internete hiçbir veri göndermez; indeksleme ve vektör araması tamamen yerelde çalışır. Ancak bir MCP istemcisi `ara()` veya `getir()` sonucunu okuduğunda, döndürülen bu parçalar istemcinin bağlı olduğu dil modeline iletilir. Yani **indeks yerelde kalır, modele sadece ilgili parçalar gider**. Tamamen çevrimdışı kullanım için yerel bir LLM kullanan MCP istemcisi gerekir.

---

## 5 Dakikada Kurulum

### Gereksinimler
- **Python 3.10 veya üzeri**
- **RAM / VRAM:** `Bilge-embedding-1B` için önerilen ~4 GB VRAM (CUDA GPU) veya ~6–8 GB RAM (CPU)

### Adım 1: Repoyu klonlayın ve sanal ortam oluşturun

**Windows (PowerShell):**
```powershell
git clone https://github.com/alpsei/kasif.git
cd kasif
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux:**
```bash
git clone https://github.com/alpsei/kasif.git
cd kasif
python3 -m venv .venv
source .venv/bin/activate
```

### Adım 2: Kâşif ve model bağımlılıklarını kurun

```bash
# Kâşif + PDF/Word + AST kod parçalama desteğiyle kurulum
pip install -e ".[pdf,kod]"

# Bilge-embedding-1B modelini çalıştırmak için gerekli kütüphaneler
pip install "torch>=2.5.0" "transformers>=4.57.1" "sentence-transformers>=5.0.0"
```

> **NVIDIA GPU (CUDA) notu:** Windows'ta GPU hızlandırması için PyTorch'un CUDA sürümünü [pytorch.org/get-started](https://pytorch.org/get-started/locally/) üzerinden kurmanız önerilir (örn. `pip install torch --index-url https://download.pytorch.org/whl/cu124`). GPU yoksa Kâşif otomatik olarak `cpu` + `float32` ile çalışır.
>
> **İsteğe bağlı:** Yalnızca `.md`/`.txt` kullanacaksanız `pip install -e .` yeterlidir; `[pdf]` ve `[kod]` eklentileri isteğe bağlıdır.

### Adım 3: `Bilge-embedding-1B` model erişimini açın

`BILGEM-AI/Bilge-embedding-1B` Hugging Face üzerinde lisans onaylı (**gated**) olarak sunulur:

1. [BILGEM-AI/Bilge-embedding-1B](https://huggingface.co/BILGEM-AI/Bilge-embedding-1B) sayfasına gidip TÜBİTAK BİLGEM `bilge-community-1.0` lisans koşullarını onaylayın.
2. Terminalde Hugging Face hesabınızla oturum açın:
   ```bash
   huggingface-cli login
   ```
3. **Alternatif (yerel model klasörü):** Modeli bilgisayarınıza önceden indirdiyseniz `kasif.toml` içindeki `[model] name` alanına yerel klasör yolunu yazabilirsiniz; bu durumda Hugging Face girişi gerekmez.

> **Güvenlik ve yükleme notu:** `Bilge-embedding-1B` özel çift yönlü dikkat (bidirectional attention) mimari kodu içerdiği için `trust_remote_code=True` ile yüklenir. Cihaz ve veri tipi otomatik seçilir (`cuda` varsa `bfloat16`, yoksa `cpu` + `float32`). MCP sunucusu hızlı açılsın diye model yalnızca ilk `ara()` veya `guncelle()` çağrısında yüklenir (*lazy loading*).

### Adım 4: Klasörlerinizi ekleyin ve ilk indekslemeyi yapın

En kolay yol, ek bağımlılık gerektirmeyen yerleşik masaüstü arayüzünü (`kasif-gui`) açmaktır:

```bash
kasif-gui --config kasif.toml
```

Açılan pencerede:
1. **Klasör Ekle** veya **Dosya Ekle** ile aranmasını istediğiniz belgeleri/projeleri seçin.
2. **İndeksle (Güncelle)** butonuna basın. İlk çalıştırmada model indirilir/yüklenir ve yerel SQLite veritabanı (`~/.kasif/index.db`) oluşturulur.

![Kâşif Masaüstü Klasör ve İndeks Yöneticisi](docs/kasif-gui.png)

İsterseniz arayüz yerine [kasif.toml.example](kasif.toml.example) dosyasını `kasif.toml` olarak kopyalayıp el ile de düzenleyebilirsiniz:

```toml
[model]
name = "BILGEM-AI/Bilge-embedding-1B"
# Yerel klasör örneği (Windows):
# name = 'C:\Users\kullanici\modeller\Bilge-embedding-1B'
device = "auto"   # auto | cuda | cpu | mps
dtype = "auto"    # auto | bfloat16 | float32

[index]
folders = ["~/Belgelerim"]
db = "~/.kasif/index.db"

[chunk]
min_words = 200
max_words = 400
overlap_words = 40

[search]
default_k = 5
max_snippet_chars = 400
```

### Adım 5: MCP istemcinize bağlayın (Claude Code, `agy`, Cursor vb.)

Aşağıdaki örneklerde `/yol/kasif` veya `C:\\yol\\kasif` kısımlarını projeyi klonladığınız gerçek klasör yoluyla değiştirin.

#### Standart `mcpServers` JSON (Claude Code `.mcp.json`, `agy`, Cursor)

**Windows (`.venv` içindeki `kasif.exe` ile):**
```json
{
  "mcpServers": {
    "kasif": {
      "command": "C:\\yol\\kasif\\.venv\\Scripts\\kasif.exe",
      "args": [
        "--config",
        "C:\\yol\\kasif\\kasif.toml"
      ]
    }
  }
}
```

**macOS / Linux:**
```json
{
  "mcpServers": {
    "kasif": {
      "command": "/yol/kasif/.venv/bin/kasif",
      "args": [
        "--config",
        "/yol/kasif/kasif.toml"
      ]
    }
  }
}
```

*(Alternatif olarak `command` alanına Python yorumlayıcınızı verip `args` içine `["-m", "kasif.server", "--config", ".../kasif.toml"]` yazabilirsiniz.)*

#### Claude Code CLI ile tek komutla ekleme

```bash
# Windows
claude mcp add kasif -- "C:\yol\kasif\.venv\Scripts\kasif.exe" --config "C:\yol\kasif\kasif.toml"

# macOS / Linux
claude mcp add kasif -- /yol/kasif/.venv/bin/kasif --config /yol/kasif/kasif.toml
```

Bağlantı kurulduktan sonra MCP istemcinizde `/kasif-gui` (veya *"Kâşif arayüzünü aç"*) diyerek klasör yöneticisini doğrudan sohbet içinden de açabilirsiniz.

---

## MCP Araçları ve Komutları

Kâşif, oturum başına token yükünü en aza indirmek için **4 araç** ve **1 MCP promptu** sunar:

| Araç / Prompt | Açıklama |
| --- | --- |
| `ara(sorgu, k=5, tur=None)` | Yerel indekste Türkçe anlamsal arama yapar (`tur`: `"hepsi"`, `"belge"`, `"kod"`). Dosya yolu, satır/sayfa aralığı, kısaltılmış özet ve varsa bağlı görsel bilgisini döndürür. |
| `getir(dosya, baslangic, bitis, gorsel_dahil=False)` | Yalnızca `kasif.toml` içinde izin verilen klasör/dosyaların ilgili satır/sayfa/paragraf aralığını okur. `gorsel_dahil=True` ile PDF/Word içindeki gömülü görselleri MCP `ImageContent` (base64) olarak ekler. |
| `guncelle()` | İzinli yolları tarar, yalnızca yeni veya hash'i değişen dosyaları indeksler, silinen dosyaları (ve önbellekteki görsellerini) veritabanından temizler. |
| `gui_ac()` | Parametre almaz; sunucunun aktif `kasif.toml` yoluyla `kasif-gui` masaüstü yönetim penceresini arka planda açar (`kasif.toml` MCP tarafında salt okunur kalır). |
| Prompt: `kasif-gui` | Claude Code, `agy`, Cursor vb. MCP istemcilerinden doğrudan `gui_ac` aracını tetikleyip pencereyi açar. |

---

## Değerlendirme Sonuçları

### 1. Türkçe Anlamsal Arama Ölçümü (`eval/`)

[eval/run_eval.py](eval/run_eval.py) ile 11 dosya (6 Türkçe belge + 5 kod dosyası, 33 parça) ve 24 anlam bazlı Türkçe soru üzerinde gerçek `Bilge-embedding-1B` (`cuda` / `bfloat16`, `dim=2048`) ölçümleri ([eval/rapor.md](eval/rapor.md)):

| Metrik | Sonuç |
| --- | --- |
| **Genel Recall@1 / Recall@5** | **%95,8** (23/24) / **%100,0** (24/24) |
| **Belge (`tur="belge"`) R@1 / R@5** | %92,9 (13/14) / %100,0 (14/14) |
| **Kod (`tur="kod"`) R@1 / R@5** | %100,0 (10/10) / %100,0 (10/10) |
| **Ortalama sorgu süresi** | **71,4 ms** |
| **`float16` vs `float32` depolama** | Aynı doğruluk (maks. skor farkı `±0,00126`), **%36,8** daha küçük DB (`304 KB → 192 KB`) |
| **Bağlam / token tasarrufu** | Tüm korpus (`~3.817` token) yerine `ara(k=3)` + `getir(top-1)` (`~448` token) ile **%88,3 azalma** |

### 2. Canlı Claude Code A/B Token ve Maliyet Kıyaslaması (75 Sayfalık Gerçek PDF)

75 sayfalık gerçek bir gömülü sistemler ders notu PDF'i (**32 parça**, **197 benzersiz görsel**) üzerinde aynı Türkçe soru (*STM32F4 LED pinleri + EXTI blok diyagramı görseli*), `claude -p ... --output-format json` komutuyla iki ayrı sıfır oturumda (`claude-sonnet-5-5`) test edildi:

| Metrik | Kâşif ile (MCP `ara` + `getir`) | Kâşif olmadan (Doğrudan `Read`) | Fark / Tasarruf |
| --- | ---: | ---: | ---: |
| **Toplam maliyet** | **$0,056** | $0,571 | **%90,2 tasarruf (~10,2× ucuz)** |
| **Yeni bağlam tokeni (`cache_creation`)** | **6.252** | 136.910 | **%95,4 azalma (~21,9× az)** |
| **Çıktı tokeni** | 1.776 | 1.476 | — |
| **API yanıt süresi** | **15,0 sn** | 24,3 sn | **%38,4 daha hızlı** |
| **Toplam süre** | 28,5 sn | 25,0 sn | Yerel model ilk yükleme dahil |

- **Aynı doğruluk:** Her iki yöntem de hem STM32F4 LED pinlerini hem EXTI blok diyagramı görselini eksiksiz ve doğru yanıtladı.
- **Maliyet ve bağlam kazanımı:** Kâşif tüm 75 sayfalık PDF'i modele göndermek yerine yalnızca ilgili slayt ve görselleri aktardığı için oturum maliyetini **10,2 kat**, yeni bağlam tokenini **21,9 kat** düşürdü.
- **API hızı:** Çok daha küçük bağlam sayesinde LLM API yanıt süresi **%38,4** kısaldı; toplam süredeki +3,5 sn fark yalnızca yerel embedding modelinin soğuk başlatma süresinden kaynaklandı.

### 3. Canlı `agy` A/B Token ve Performans Kıyaslaması (75 Sayfalık Gerçek PDF)

Aynı 75 sayfalık gömülü sistemler PDF'i ve aynı soru (*STM32F4 yeşil/turuncu LED pinleri + EXTI blok diyagramı ve görseli*), `agy` üzerinde sıfır bağlamla (soğuk cache) ve aynı modelle iki izole oturumun gerçek transcript kayıtlarıyla ölçüldü:

| Metrik | Kâşif ile (MCP `ara` + `getir`) | Kâşif olmadan (Doğrudan `read_file`) | Fark / Tasarruf |
| --- | ---: | ---: | ---: |
| **Yeni (`uncached`) girdi tokeni** | **36.122** *(cevap anı: 32.382)* | 64.877 *(cevap anı: 61.920)* | **%44,3 azalma (~1,80× az)** |
| **Cache okuma tokeni** | **111.844** *(cevap anı: 84.826)* | 127.856 *(cevap anı: 67.986)* | **%12,5 azalma** |
| **Efektif girdi (`cache = %10`)** | **47.306** *(cevap anı: 40.865)* | 77.663 *(cevap anı: 68.719)* | **%39,1 azalma (~1,64× az)** |
| **Çıktı tokeni** | **4.090** *(cevap anı: 4.065)* | 5.114 *(cevap anı: 5.044)* | **%20,0 azalma** |
| **Zirve bağlam (Peak Context)** | **30.758 token** | 62.827 token | **%51,0 azalma (yarı yarıya)** |
| **Toplam süre** | **53 sn** | 109 sn (1 dk 49 sn) | **%51,4 daha hızlı (2,06×)** |
| **Diyagramı PNG olarak çıkarma** | **Evet** (`media_0.png`) | Hayır | Yalnızca Kâşif ile |

- **Aynı doğruluk, ekstra görsel yeteneği:** Her iki yöntem de LED pinlerini (`PD12`, `PD13`) ve Sayfa 52'deki EXTI diyagramını doğru okudu; Kâşif ek olarak gömülü diyagramı ayrı PNG dosyası olarak sunabildi.
- **Bağlam ve hız farkı:** `read_file` sayfa seçemediği için 75 sayfanın tamamını (~46 bin ham token) tek seferde bağlama yükleyip 109 sn sürerken, Kâşif yalnızca ilgili 2–4 sayfayı çekerek zirve bağlamı **yarıya (%51)** indirdi, yanıt süresini **2,06×** hızlandırdı ve tipik API fiyatlandırmasında toplam maliyeti **~%33** düşürdü *(Kâşif'in daha fazla araç turu — 6–7 vs 3–4 — atmasına rağmen)*.
- **Ne zaman hangisi avantajlı?** 3–10 sayfalık çok küçük tek PDF'lerde doğrudan okuma benzer maliyette olabilir; ancak 75+ sayfalık belgelerde, çoklu PDF klasörlerinde ve devam eden sohbetlerde Kâşif bağlamı ve maliyeti sabit tutarak belirgin avantaj sağlar.

---

## Geliştirme ve Testler

```bash
# Geliştirme bağımlılıklarıyla kurulum ve birim testleri (model indirmez, FakeEmbedder kullanır)
pip install -e ".[pdf,kod,dev]"
pytest -v
```

Değerlendirme setini kendi makinenizde çalıştırmak için:

```bash
python eval/run_eval.py --model BILGEM-AI/Bilge-embedding-1B
```

---

## Lisans ve Marka Atfı

- Kâşif kaynak kodu **[MIT Lisansı](LICENSE)** ile lisanslanmıştır.
- **Built with Bilge** (*Bilge ile geliştirilmiştir*) — Varsayılan olarak desteklenen `BILGEM-AI/Bilge-embedding-1B` modeli TÜBİTAK BİLGEM'in ayrı **`bilge-community-1.0`** lisansına ve marka/adlandırma politikasına tabidir ([https://bilge.gov.tr/license](https://bilge.gov.tr/license)). Model ağırlıkları bu repoda dağıtılmaz; kullanıcılar modeli doğrudan Hugging Face üzerinden kendi onaylarıyla edinir.
