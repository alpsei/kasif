// Arama sonuçlarını sayfalama ve eşleşen kelimeleri özet içinde vurgulama

export interface AramaKaydi {
  dosya: string;
  satirBaslangic: number;
  metin: string;
  skor: number;
}

export function sonuclariSayfala(
  kayitlar: AramaKaydi[],
  sayfaNo: number,
  sayfaBoyutu: number = 10
): { ogeler: AramaKaydi[]; toplamSayfa: number } {
  // Arama listesini istenen sayfa numarasına göre dilimler
  const guvenliBoyut = Math.max(1, sayfaBoyutu);
  const toplamSayfa = Math.max(1, Math.ceil(kayitlar.length / guvenliBoyut));
  const guvenliSayfa = Math.min(Math.max(1, sayfaNo), toplamSayfa);
  const baslangic = (guvenliSayfa - 1) * guvenliBoyut;
  return {
    ogeler: kayitlar.slice(baslangic, baslangic + guvenliBoyut),
    toplamSayfa,
  };
}

export function vurguluOzetOlustur(metin: string, arananKelimeler: string[], enFazlaKarakter = 180): string {
  // Uzun belgeden kısa önizleme keser ve eşleşen terimleri kalın işaretler
  let ozet = metin.replace(/\s+/g, " ").trim();
  if (ozet.length > enFazlaKarakter) {
    ozet = ozet.slice(0, enFazlaKarakter - 3).trimEnd() + "...";
  }
  for (const kelime of arananKelimeler) {
    if (!kelime.trim()) continue;
    const desen = new RegExp(`(${kelime})`, "gi");
    ozet = ozet.replace(desen, "**$1**");
  }
  return ozet;
}
