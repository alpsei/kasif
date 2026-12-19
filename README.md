<p align="center">
  <img src="src/kasif/ui/assets/kasif_icon.png" alt="Kâşif Logosu" width="84" height="84" />
</p>

<h1 align="center">Kâşif</h1>

<p align="center">
  <strong>Türkçe belgeler, kod tabanları ve görseller için yerel anlamsal arama, masaüstü RAG sohbet uygulaması ve MCP sunucusu.</strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10%2B-255E8A?style=flat-square" alt="Python 3.10+" />
  <img src="https://img.shields.io/badge/Tauri-v2-24C8DB?style=flat-square" alt="Tauri v2" />
  <img src="https://img.shields.io/badge/FastAPI-Local%20SSE-009688?style=flat-square" alt="FastAPI" />
  <img src="https://img.shields.io/badge/SQLite-FTS5%20%2B%20Vektör-0F3B57?style=flat-square" alt="SQLite FTS5" />
  <img src="https://img.shields.io/badge/VRAM-6%20GB%20Dostu-16A34A?style=flat-square" alt="6 GB VRAM Dostu" />
  <img src="https://img.shields.io/badge/Lisans-MIT-slate?style=flat-square" alt="MIT Lisansı" />
</p>

> **Built with Bilge** (*Bilge ile geliştirilmiştir*) — [bilge.gov.tr/license](https://bilge.gov.tr/license).
> Kâşif bağımsız bir açık kaynak projesidir; resmi bir TÜBİTAK BİLGEM ürünü değildir.

---

## Kâşif Nedir?

**Kâşif**, bilgisayarınızdaki Türkçe belgeleri, teknik PDF'leri, sunumları, tabloları, kaynak kodlarını ve yerel görselleri tamamen kendi cihazınızda indeksleyen; hem **Tauri v2 masaüstü sohbet ve görsel arama uygulaması** hem de **MCP (Model Context Protocol) sunucusu** olarak çalışan gizlilik odaklı bir yerel arama motorudur.

- **Veri minimizasyonu ve gizlilik:** İndeksleme, OCR ve vektör araması tamamen makinenizde (SQLite + numpy) yapılır; Kâşif'in çekirdeği belgelerinizi internete yüklemez. Uzak bir LLM veya MCP istemcisi kullandığınızda **indeks yerelde kalır, modele yalnızca ilgili parçalar gider**. Ollama veya LM Studio ile eşleştirildiğinde uçtan uca tamamen çevrimdışı çalışır.
- **Yüksek token ve maliyet tasarrufu:** Onlarca sayfalık PDF'lerin veya tüm proje klasörlerinin tamamını modele göndermek yerine yalnızca en alakalı bölümleri aktarır.

---

## Öne Çıkan Özellikler

- **Yerel Türkçe Semantik RAG (`BILGEM-AI/Bilge-embedding-1B`) ve Katı RAG (`strict_rag`):**
  - 2048 boyutlu `Bilge-embedding-1B` vektörleri `float16` BLOB olarak saklanır; dinamik benzerlik eşiği (varsayılan `0,45`) alakasız gürültüyü eler.
  - **Katı RAG** açıkken eşiği geçen belge parçası yoksa model çağrısı yapmadan sıfır tokenla kısa devre yanıt verir.
  - Anlık yerel `w-bilge / wo-bilge` payload token karşılaştırması ile her yanıtta sağlanan tasarrufu gösterir.
- **Çoklu Belge Desteği + Otomatik PDF OCR (`pypdfium2` + `RapidOCR`):**
  - `.pdf`, `.docx`, `.xlsx`, `.csv`, `.html`/`.htm`, `.pptx`, `.md`, `.txt` belgeleri ile isteğe bağlı `tree-sitter` AST destekli kod dosyaları (`.py`, `.js`/`.ts`, `.c`/`.cpp`, `.cs`).
  - PDF sayfalarındaki anlamlı gömülü görseller (kod ekran görüntüsü, yazmaç tablosu, grafik — `>= 150×150 px`) ve düşük metinli (`< 80` karakter) taranmış/slayt sayfaları `pypdfium2` + CPU tabanlı `RapidOCR` ile **tek geçişte** okunur; çıkan OCR metinleri hem Sohbet RAG (`chunks`) hem de Görsel Arama hattına aktarılır.
- **Hibrit Görsel Arama (`alpsei/gozcu-bilge-v2` + `SigLIP` + `RapidOCR` + SQLite FTS5):**
  - Yerel `.png`, `.jpg`, `.jpeg`, `.webp` dosyaları ve PDF içinden çıkarılan slayt/diyagram görselleri 768 boyutlu `DualResidualMLP` (`alpsei/gozcu-bilge-v2`) vektörleriyle indekslenir.
  - Görsel benzerlik skoru, Türkçe karakter/büyük-küçük harf duyarsız **SQLite FTS5** OCR aramasıyla birleştirilir (`Hibrit` / `Görsel` / `Metin` rozetleri). `AUROC`, `AUPRC`, `EXTI_PR`, `OAuth` gibi teknik terimler geçen slayt ve ekran görüntüleri doğrudan öne çıkar; PDF görsellerine tıklandığında kaynak PDF dosyası varsayılan uygulamada açılır.
- **6 GB VRAM Dostu Tembel Yükleme ve Otomatik Model Yöneticisi:**
  - RTX 4050 (6 GB VRAM) gibi orta seviye GPU'lara göre tasarlanmıştır: görsel indekslerken yalnızca `SiglipVisionModel` yüklenir ve iş bitiminde `del` + `gc.collect()` + `torch.cuda.empty_cache()` ile VRAM boşaltılır. Metinle görsel aramada SigLIP hiç yüklenmez; RapidOCR ise tamamen CPU üzerinde (0 MB VRAM) çalışır.
  - İlk açılışta eksik modelleri otomatik tespit eden **Model Kurulumu** ekranı ve **Ayarlar > Modeller** sekmesi ile mevcut yerel klasörü seçebilir veya Hugging Face'den canlı yüzde + MB/GB ilerlemesiyle indirebilirsiniz. Görsel arama modelleri isteğe bağlıdır; yalnızca `bilge` ile devam edilebilir.
- **Esnek LLM Desteği ve Yerel Düşünme Modu Kontrolü:**
  - **Yerel / OpenAI Uyumlu API:** Ollama, LM Studio veya uzak OpenAI uyumlu sunucularla SSE akışı; `qwen3.5:4b` gibi yerel düşünme destekli modeller için varsayılan kapalı **Yerel Model Düşünme Modu (Thinking)** (`think: false`, `/no_think`, akış `<think>` temizleme ve boş-yanıt koruması).
  - **Abonelik Tabanlı Vanilya CLI Sağlayıcıları:** Sistemde kurulu `claude`, `agy`, `codex` CLI'larını MCP'siz izole modda çalıştırarak ek API anahtarı olmadan yerel RAG bağlamıyla sohbet imkânı.
- **Dahili MCP Sunucusu:**
  - Claude Code, `agy`, Cursor ve diğer MCP istemcileri için 5 hafif araç (`ara`, `getir`, `search_images`, `guncelle`, `gui_ac`) ve `kasif-gui` promptu.

---

## Ekran Görüntüleri

### 1. Yerel Semantik Sohbet, Katı RAG ve Token Tasarrufu
Katı RAG aktifken Türkçe teknik soruya kaynak alıntılı yanıt, açık **Kaynaklar** çekmecesi ve anlık `w-bilge / wo-bilge` token karşılaştırması.

![Kâşif Sohbet ve Katı RAG Ekranı](docs/screenshots/chat-rag.png)

### 2. Hibrit Görsel Arama (`Gözcü-Bilge v2` + `RapidOCR` + `FTS5`)
Türkçe sorguyla yerel görseller ve PDF içindeki slayt/diyagramlar arasında hibrit arama; `Hibrit`, `Metin`, `Görsel` eşleşme rozetleri ve kaynak PDF sayfa bilgisi (`ornek_ders_notu.pdf (Sayfa 12)`).

![Kâşif Hibrit Görsel Arama Ekranı](docs/screenshots/image-search.png)

### 3. İlk Açılış Model Kurulumu ve Yöneticisi
Zorunlu `BİLGE` ve isteğe bağlı görsel arama modelleri (`SigLIP`, `Gözcü-Bilge v2`) için durum takibi, yerel klasör seçimi ve canlı Hugging Face indirme arayüzü.

![Kâşif Model Kurulumu Ekranı](docs/screenshots/model-setup.png)

### 4. Ayarlar (`Genel & RAG` ve `Modeller`)
Yerel / OpenAI uyumlu API bağlantısı, **Yerel Model Düşünme Modu (Thinking)** anahtarı, dinamik RAG eşiği, Katı RAG ve CLI sağlayıcı durumları.

![Kâşif Ayarlar Penceresi](docs/screenshots/settings.png)

---

## Mimari Özet

```text
kasif/
├── desktop/                       # Tauri v2 + React 19 + TypeScript + Tailwind CSS v4 + shadcn/ui
│   ├── src/
│   │   ├── App.tsx                # Ana durum, SSE sohbet/indeks akışı ve model kurulum kontrolü
│   │   ├── lib/api.ts             # Dinamik portlu yerel FastAPI REST/SSE istemcisi
│   │   └── components/            # Sidebar, TopBar, ChatArea, ImageSearchView, ModelSetupModal, SettingsModal
│   └── src-tauri/                 # Rust sidecar: boş port seçimi, python -m kasif.api yaşam döngüsü, dialog eklentisi
├── src/kasif/
│   ├── api.py                     # Yerel FastAPI + Uvicorn (127.0.0.1) REST + SSE arka ucu
│   ├── server.py                  # MCP sunucusu (ara, getir, search_images, guncelle, gui_ac)
│   ├── embed.py                   # BilgeEmbedder (lazy loading, CUDA BF16 / CPU FP32)
│   ├── vision.py                  # GozcuVisionEmbedder (alpsei/gozcu-bilge-v2, 768-dim DualResidualMLP)
│   ├── ocr.py                     # CPU tabanlı tembel RapidImageOCR (rapidocr-onnxruntime)
│   ├── models_manager.py          # Model durum tespiti, yerel klasör doğrulama ve SSE HF indirici
│   ├── store.py                   # index.db: files, chunks (float16), images, image_embeddings (float32) + image_ocr_fts (FTS5)
│   ├── chat_store.py              # Ayrı chat.db (oturum/mesaj geçmişi) ve chat_settings.json (sağlayıcı/model_paths)
│   ├── indexer.py                 # Artımlı belge/kod + PDF OCR + görsel indeksleme ve hibrit arama
│   ├── chunkers/                  # belge.py, pdf_docx.py (pypdf + pypdfium2), extra_docs.py, kod.py
│   └── providers/                 # openai_compat.py (Ollama/Thinking), cli.py (claude/agy/codex), tokens.py
└── tests/                         # Birim, API, hibrit görsel arama, PDF OCR ve model yöneticisi testleri
```

**Çift SQLite ayrımı:**
- **`~/.kasif/index.db`** (MCP ve masaüstü uygulaması ortak kullanır): Metin parçaları (`chunks`, `float16`), gömülü belge görselleri (`images`), görsel arama vektörleri (`image_embeddings`, 768-dim `float32`, `ocr_text`, `source_pdf`, `page_number`) ve `image_ocr_fts` (FTS5). PDF görsel önbelleği `~/.kasif/pdf_images/` altında tutulur.
- **`~/.kasif/chat.db`** ve **`~/.kasif/chat_settings.json`**: Sohbet geçmişi, sağlayıcı tercihleri, `local_thinking_enabled` ve özel `model_paths` ayarları `index.db`'den tamamen ayrı saklanır.

---

## Kurulum ve Çalıştırma

### Gereksinimler
- **Python 3.12** (3.10+ uyumlu)
- **Node.js 20+** ve **Rust** (yalnızca Tauri v2 masaüstü uygulamasını derlemek/geliştirmek için)
- **Donanım:** NVIDIA CUDA destekli GPU önerilir (**6 GB VRAM** ile akıcı çalışır); GPU yoksa otomatik olarak CPU (`float32`) moduna geçer.

### 1. Repoyu klonlayın ve Python ortamını hazırlayın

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

### 2. PyTorch (CUDA) ve Kâşif bağımlılıklarını kurun

```bash
# NVIDIA GPU (CUDA 12.4) için PyTorch (CPU kullanacaksanız standart `pip install torch` yeterlidir)
pip install torch --index-url https://download.pytorch.org/whl/cu124

# Kâşif + belge/PDF OCR + görsel arama/RapidOCR + yerel FastAPI arka ucu
pip install -e ".[pdf,vision,api]"

# BİLGE ve SigLIP modelleri için çekirdek kütüphaneler
pip install "transformers>=4.57.1" "sentence-transformers>=5.0.0"

# (İsteğe bağlı) Kod dosyaları için çevrimdışı tree-sitter AST desteği ve testler
pip install -e ".[kod,dev]"
```

### 3. İlk Açılışta Model Kurulumu

`BILGEM-AI/Bilge-embedding-1B` Hugging Face üzerinde lisans onaylı (*gated*) bir modeldir:
1. [BILGEM-AI/Bilge-embedding-1B](https://huggingface.co/BILGEM-AI/Bilge-embedding-1B) sayfasında TÜBİTAK BİLGEM `bilge-community-1.0` lisansını onaylayın ve terminalde `huggingface-cli login` ile giriş yapın.
2. Masaüstü uygulamasını başlattığınızda eksik modeller **Model Kurulumu** ekranında otomatik listelenir:
   - Modelleri daha önce indirdiyseniz **Klasör Seç** ile yerel klasörü gösterebilirsiniz (`chat_settings.json` içine kaydedilir).
   - Veya **İndir** butonuyla Hugging Face üzerinden canlı yüzde ve MB/GB ilerlemesiyle indirebilirsiniz.
   - Görsel arama modelleri (`google/siglip-so400m-patch14-384` ve `alpsei/gozcu-bilge-v2`) isteğe bağlıdır; dilediğiniz zaman **Ayarlar > Modeller** sekmesinden eklenebilir.

### 4. Masaüstü Uygulamasını (Tauri v2) Başlatın

Tauri uygulaması açıldığında yerel FastAPI arka ucunu (`python -m kasif.api`) dinamik boş portta otomatik başlatır ve kapanırken temizler:

```bash
cd desktop
npm install
npm run tauri dev
```

Üretim paketi oluşturmak için:
```bash
cd desktop
npm run tauri build
```

*(Yalnızca yerel API sunucusunu bağımsız çalıştırmak için: `python -m kasif.api --host 127.0.0.1 --port 8765 --config kasif.toml`)*

### 5. MCP İstemcisine Bağlama (Claude Code, `agy`, Cursor vb.)

Aşağıdaki örnekte `/yol/kasif` (veya Windows'ta `C:\\yol\\kasif`) kısmını kendi proje klasörünüzle değiştirin:

```json
{
  "mcpServers": {
    "kasif": {
      "command": "C:\\yol\\kasif\\.venv\\Scripts\\kasif.exe",
      "args": ["--config", "C:\\yol\\kasif\\kasif.toml"]
    }
  }
}
```

#### MCP Araçları

| Araç / Prompt | Açıklama |
| --- | --- |
| `ara(sorgu, k=5, tur=None)` | Yerel indekste Türkçe anlamsal metin/kod araması (`tur`: `"hepsi"`, `"belge"`, `"kod"`). |
| `getir(dosya, baslangic, bitis, gorsel_dahil=False)` | İzinli klasördeki dosyadan ilgili aralığı ve istenirse gömülü görselleri (`ImageContent`) okur. |
| `search_images(sorgu, k=5)` | Türkçe sorguyla yerel görseller ve PDF slaytları üzerinde `Gözcü-Bilge v2 + RapidOCR FTS5` hibrit araması yapar. |
| `guncelle()` | Değişen dosyaları, PDF OCR metinlerini ve görselleri artımlı indeksler; silinenleri temizler. |
| `gui_ac()` / Prompt `kasif-gui` | Aktif `kasif.toml` ile masaüstü yönetim arayüzünü açar (`kasif.toml` MCP tarafında salt okunur kalır). |

---

## Değerlendirme Sonuçları

![Kâşif Canlı A/B Performans ve Maliyet Kıyaslaması](docs/benchmark.png)

### Türkçe Anlamsal Arama (`eval/rapor.md`)
11 dosya (6 Türkçe belge + 5 kod dosyası, 33 parça) ve 24 Türkçe soru üzerinde gerçek `Bilge-embedding-1B` (`cuda` / `bfloat16`) ölçümleri:

| Metrik | Sonuç |
| --- | --- |
| **Genel Recall@1 / Recall@5** | **%95,8** (23/24) / **%100,0** (24/24) |
| **Belge R@1 / R@5** | %92,9 (13/14) / %100,0 (14/14) |
| **Kod R@1 / R@5** | %100,0 (10/10) / %100,0 (10/10) |
| **Ortalama sorgu süresi** | **71,4 ms** |
| **`float16` depolama kazancı** | Aynı doğruluk, **%36,8** daha küçük veritabanı |
| **Bağlam / token tasarrufu** | Tüm korpus yerine ilgili parçalarla **%88,3** azalma |

### Canlı A/B Testi (75 Sayfalık Gerçek PDF)

| İstemci | Kâşif ile | Kâşif olmadan | Kazanım |
| --- | --- | --- | --- |
| **Claude Code** | `$0,056` · `6.252` yeni bağlam tokeni · `15,0 sn` API | `$0,571` · `136.910` yeni bağlam tokeni · `24,3 sn` API | **%90,2 maliyet tasarrufu**, **%95,4 daha az bağlam**, **%38,4 daha hızlı** |
| **`agy`** | `36.122` uncached girdi · `30.758` zirve bağlam · `53 sn` | `64.877` uncached girdi · `62.827` zirve bağlam · `109 sn` | **%44,3 daha az girdi**, **%51,0 daha küçük zirve**, **2,06× daha hızlı** |

---

## Geliştirme ve Testler

```bash
# Tüm birim, API, görsel arama, PDF OCR ve model yöneticisi testleri (model indirmez, mock kullanır)
pytest -v

# Tauri ön yüz derleme doğrulaması
cd desktop && npm run build
```

---

## Lisans ve Marka Atfı

- Kâşif kaynak kodu **[MIT Lisansı](LICENSE)** ile sunulur.
- **Built with Bilge** (*Bilge ile geliştirilmiştir*) — `BILGEM-AI/Bilge-embedding-1B` modeli TÜBİTAK BİLGEM'in **`bilge-community-1.0`** lisansına tabidir ([https://bilge.gov.tr/license](https://bilge.gov.tr/license)).
- **Görsel Arama Adaptörü:** `alpsei/gozcu-bilge-v2` ağırlıkları Apache 2.0 ile sunulur; görsel omurga olarak `google/siglip-so400m-patch14-384` kullanılır. Model ağırlıkları bu repoda dağıtılmaz.
