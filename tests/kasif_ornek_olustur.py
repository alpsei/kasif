from pathlib import Path
from openpyxl import Workbook
from docx import Document
from pptx import Presentation

hedef = Path.home() / "Desktop" / "kasif_test_dosyalari"
hedef.mkdir(parents=True, exist_ok=True)

# 1. CSV dosyası (noktalı virgül ayırıcılı, Türkçe karakterli)
(hedef / "donanim_envanteri.csv").write_text(
    "Cihaz;Islemci;Ekran Karti;VRAM;Durum\n"
    "HP Victus 15;Intel i7-13700H;RTX 4050;6 GB;Aktif\n"
    "Casper Nirvana D300;Intel i7-7700;GTX 1050 Ti;4 GB;Yedek\n"
    "Sunucu Node 1;AMD Ryzen 9;RTX 3090;24 GB;Bakimda\n",
    encoding="utf-8-sig",
)

# 2. HTML dosyası (script/style temizleme testi için)
(hedef / "proje_notlari.html").write_text(
    """<!DOCTYPE html>
<html lang="tr">
<head>
  <meta charset="UTF-8">
  <title>Kâşif Mimari Notları</title>
  <style>body { color: #333; }</style>
  <script>console.log("bu gizli metin indekslememeli");</script>
</head>
<body>
  <h1>Kâşif Yerel Arama Motoru</h1>
  <p>Sistem iki ayrı veritabanı kullanır: metin parçaları için index.db ve sohbet geçmişi için chat.db.</p>
  <table>
    <tr><th>Bileşen</th><th>Görev</th></tr>
    <tr><td>Bilge-embedding-1B</td><td>2048 boyutlu Türkçe vektör üretimi</td></tr>
    <tr><td>PySide6</td><td>Tarayıcısız masaüstü sohbet arayüzü</td></tr>
  </table>
</body>
</html>""",
    encoding="utf-8",
)

# 3. Excel (.xlsx) dosyası
wb = Workbook()
ws = wb.active
ws.title = "VRAM_Testleri"
ws.append(["Model", "Quantization", "Ortalama VRAM", "Baglam Hizi"])
ws.append(["gemma3:4b", "Q4_K_M", "3.4 GB", "Hızlı"])
ws.append(["qwen2.5:3b", "Q4_K_M", "2.6 GB", "Çok Hızlı"])
ws.append(["qwen2.5:7b", "Q4_K_M", "5.1 GB", "Orta"])
wb.save(hedef / "model_karsilastirma.xlsx")

# 4. Word (.docx) dosyası
doc = Document()
doc.add_heading("Bitirme Tezi Haftalık Toplantı Özeti", level=1)
doc.add_paragraph("Toplantı tarihi: 18 Aralık 2026. Katılımcılar: Alper ve ekip arkadaşı.")
doc.add_paragraph("Karar: İlaç yeniden konumlandırma modelinde HGT ve HyperGCN katmanları birlikte test edilecek.")
doc.save(hedef / "toplanti_ozeti.docx")

# 5. PowerPoint (.pptx) dosyası (konuşmacı notlu)
prs = Presentation()
slide = prs.slides.add_slide(prs.slide_layouts[1])
slide.shapes.title.text = "Gözcü-Bilge v1 Entegrasyon Planı"
slide.placeholders[1].text = "768 boyutlu görsel-metin adaptörü.\nModeller ihtiyaç anında yüklenecek (lazy loading)."
slide.notes_slide.notes_text_frame.text = "Sunum notu: 6 GB VRAM sınırını aşmamak için metin ve görsel modelleri aynı anda bellekte tutulmayacak."
prs.save(hedef / "sunum_plani.pptx")

print(f"5 test dosyası şuraya oluşturuldu: {hedef}")