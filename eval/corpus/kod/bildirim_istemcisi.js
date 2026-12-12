// Bildirim kuyruğu, üstel geri çekilmeli yeniden deneme ve webhook doğrulama

export function epostaKuyrugaEkle(kuyruk, alici, konu, govde) {
  // Gönderilecek e-posta görevini öncelikli kuyruğa ekler
  const gorev = {
    id: `${Date.now()}-${Math.random().toString(16).slice(2, 8)}`,
    alici: alici.trim().toLowerCase(),
    konu,
    govde,
    denemeSayisi: 0,
  };
  kuyruk.push(gorev);
  return gorev.id;
}

export async function tekrarDeneGeriCekilme(islemFn, enFazlaDeneme = 4, tabanMs = 250) {
  // Geçici ağ hatalarında bekleme süresini her seferinde ikiye katlayarak işlemi tekrarlar
  let sonHata = null;
  for (let deneme = 0; deneme < enFazlaDeneme; deneme += 1) {
    try {
      return await islemFn();
    } catch (hata) {
      sonHata = hata;
      const bekleme = tabanMs * Math.pow(2, deneme);
      await new Promise((coz) => setTimeout(coz, bekleme));
    }
  }
  throw sonHata;
}

export function smsDogrulamaKoduUret(haneSayisi = 6) {
  // Tek kullanımlık sayısal SMS giriş doğrulama kodu üretir
  let kod = "";
  for (let i = 0; i < haneSayisi; i += 1) {
    kod += Math.floor(Math.random() * 10).toString();
  }
  return kod;
}
