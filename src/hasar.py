"""
hasar.py — Sentetik ekspertiz verisi ve hasar puanı.

Veri setinde hasar bilgisi yok. Her ilana kurallı ve tohumlu bir ekspertiz raporu üretilir:
kaporta parçalarının durumu (orijinal / lokal boyalı / boyalı / değişen), yapısal işlemler
(şase, direk, göğüs sacı, podye, havuz sacı, marşpiyel), tramer (hasar kaydı) yılı ve tutarı.
Üretilen veri GERÇEK DEĞİLDİR; ekranda ve belgelerde "sentetik" diye anılır.

Çalıştırma:  python src/hasar.py   →  data/processed/ekspertiz_sentetik.csv
"""

from pathlib import Path

import numpy as np
import pandas as pd

REFERANS_YILI = 2025  # ilan fiyatları Aralık 2025 kesiti
TOHUM = 42

# TÜFE yıllık değişim (%), Aralık'tan Aralık'a. Kaynak: TCMB, "Tüketici Fiyatları" sayfası
# (TÜİK verisi), 16 Aralık 2026'da okundu. 2005 öncesi eski TL olduğu için kullanılmaz.
ENFLASYON = {
    2005: 7.72, 2006: 9.65, 2007: 8.39, 2008: 10.06, 2009: 6.53, 2010: 6.40, 2011: 10.45,
    2012: 6.16, 2013: 7.40, 2014: 8.17, 2015: 8.81, 2016: 8.53, 2017: 11.92, 2018: 20.30,
    2019: 11.84, 2020: 14.60, 2021: 36.08, 2022: 64.27, 2023: 64.77, 2024: 44.38, 2025: 30.89,
}
ILK_KAZA_YILI = min(ENFLASYON)

# Değişen parça katsayıları (alıcı algısına göre; resmi sigorta tablosuyla karşılaştırma
# reports/hasar_parca_arastirmasi.md'de). Tamponlar plastik: değişmesi puan düşürmez.
DIS_PARCALAR = {
    "kaput": ("Motor kaputu", 6),
    "tavan": ("Tavan", 5),
    "sol_on_camurluk": ("Sol ön çamurluk", 3),
    "sag_on_camurluk": ("Sağ ön çamurluk", 3),
    "sol_on_kapi": ("Sol ön kapı", 2),
    "sag_on_kapi": ("Sağ ön kapı", 2),
    "sol_arka_kapi": ("Sol arka kapı", 2),
    "sag_arka_kapi": ("Sağ arka kapı", 2),
    "sol_arka_camurluk": ("Sol arka çamurluk", 4),
    "sag_arka_camurluk": ("Sağ arka çamurluk", 4),
    "bagaj": ("Bagaj kapağı", 2),
    "on_tampon": ("Ön tampon", 0),
    "arka_tampon": ("Arka tampon", 0),
}
# Yapısal parçalar: işlem var (1) / yok (0). İşlem, değişen parça gibi tam katsayıyla sayılır.
YAPISAL = {
    "sase": ("Şase", 5),
    "direk": ("Direk", 5),
    "gogus": ("Göğüs sacı", 4),
    "podye": ("Podye", 4),
    "havuz": ("Havuz sacı", 3),
    "marspiyel": ("Marşpiyel", 2),
}
DURUM_AD = {"O": "orijinal", "L": "lokal boyalı", "B": "boyalı", "D": "değişen"}
# Boyalı parça değişenin yarısı, lokal boyalı dörtte biri sayılır (varsayım).
DURUM_CARPAN = {"O": 0.0, "L": 0.25, "B": 0.5, "D": 1.0}

# Hasar puanı (0–1): parça puanı ile tramer oranının ağırlıklı toplamı.
PARCA_TAVAN = 15.0   # bu ve üstü parça puanı en kötü sayılır (ör. kaput + şase + göğüs değişen)
TRAMER_TAVAN = 0.30  # tramerin bugünkü karşılığı araç değerinin %30'u ve üstü en kötü sayılır
PARCA_PAYI = 0.6     # puanın %60'ı parçalardan, %40'ı tramer tutarından

# Kaza bölgeleri: (olasılık, etkilenen dış parçalar yakından uzağa, ağır kazada yapısal parçalar)
BOLGELER = {
    "ön": (0.40, ["on_tampon", "kaput", "sol_on_camurluk", "sag_on_camurluk"], ["gogus", "podye", "sase"]),
    "arka": (0.30, ["arka_tampon", "bagaj", "sol_arka_camurluk", "sag_arka_camurluk"], ["havuz", "sase"]),
    "sol": (0.13, ["sol_on_kapi", "sol_arka_kapi", "sol_on_camurluk", "sol_arka_camurluk"], ["marspiyel", "direk"]),
    "sağ": (0.13, ["sag_on_kapi", "sag_arka_kapi", "sag_on_camurluk", "sag_arka_camurluk"], ["marspiyel", "direk"]),
    "tavan": (0.04, ["tavan", "kaput", "bagaj", "sol_arka_camurluk"], ["direk"]),
}
# Şiddet: (olasılık, etkilenen parça sayısı aralığı, durum olasılıkları L/B/D, tramer/değer aralığı,
#          yapısal işlem olasılıkları sırayla)
SIDDET = {
    "hafif": (0.55, (1, 2), (0.5, 0.5, 0.0), (0.01, 0.04), ()),
    "orta": (0.33, (2, 3), (0.0, 0.6, 0.4), (0.04, 0.12), (0.05,)),
    "ağır": (0.12, (3, 4), (0.0, 0.3, 0.7), (0.12, 0.35), (0.5, 0.3, 0.2)),
}


def enflasyon_carpani(yil):
    """Kaza yılındaki 1 TL'nin Aralık 2025 TL'si karşılığı. Kaza yılın ortasında varsayılır:
    kaza yılının oranının yarısı (karekök) ve sonraki yılların oranlarının tamamı çarpılır."""
    yil = np.asarray(yil)
    yillar = np.array(sorted(ENFLASYON))
    oran = 1 + np.array([ENFLASYON[y] for y in yillar]) / 100
    sonrasi = np.cumprod(oran[::-1])[::-1]  # y..2025 çarpımı
    idx = np.clip(yil - yillar[0], 0, len(yillar) - 1)
    return sonrasi[idx] / np.sqrt(oran[idx])


def bugunku_deger(tutar, yil):
    """Kaza yılındaki tutarın Aralık 2025 TL'si karşılığı. yil 0 ise (kayıt yok) 0 döner."""
    tutar = np.asarray(tutar, dtype=float)
    yil = np.asarray(yil)
    kayit = yil >= ILK_KAZA_YILI
    return np.where(kayit, tutar * enflasyon_carpani(np.where(kayit, yil, ILK_KAZA_YILI)), 0.0)


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def ekspertiz_uret(df, tohum=TOHUM):
    """Her ilan için sentetik ekspertiz. df: year, km, price sütunları (satır sırası korunur).
    Döner: DataFrame (dış parça durum kodları O/L/B/D, yapısal 0/1, tramer_yil, tramer_tutar)."""
    rng = np.random.default_rng(tohum)
    n = len(df)
    year = df["year"].to_numpy()
    yas = np.maximum(REFERANS_YILI - year, 0)
    km = df["km"].to_numpy(dtype=float) / 100_000
    price = df["price"].to_numpy(dtype=float)

    durum = {p: np.full(n, "O", dtype="<U1") for p in DIS_PARCALAR}
    yapisal = {p: np.zeros(n, dtype=np.int8) for p in YAPISAL}
    tramer_yil = np.zeros(n, dtype=np.int16)
    tramer_tutar = np.zeros(n, dtype=np.int64)

    # Kaza (tramer kaydı) olasılığı yaş ve km arttıkça artar (varsayım).
    kaza = rng.random(n) < _sigmoid(-2.1 + 0.12 * yas + 0.25 * km)
    bolge_ad = list(BOLGELER)
    bolge = rng.choice(len(bolge_ad), size=n, p=[BOLGELER[b][0] for b in bolge_ad])
    siddet_ad = list(SIDDET)
    siddet = rng.choice(len(siddet_ad), size=n, p=[SIDDET[s][0] for s in siddet_ad])
    u_durum = rng.random((n, 4))
    u_sayi = rng.random(n)
    u_yapisal = rng.random((n, 3))
    u_tramer = rng.random(n)
    u_yil = rng.random(n)

    for bi, b in enumerate(bolge_ad):
        _, dis, yap = BOLGELER[b]
        for si, s in enumerate(siddet_ad):
            _, (k_min, k_max), (pl, pb, _pd), (t_min, t_max), p_yap = SIDDET[s]
            m = kaza & (bolge == bi) & (siddet == si)
            if not m.any():
                continue
            k = k_min + (u_sayi[m] * (k_max - k_min + 1)).astype(int)
            for pos, parca in enumerate(dis):
                etkilenen = k > pos
                u = u_durum[m, pos]
                yeni = np.where(u < pl, "L", np.where(u < pl + pb, "B", "D"))
                if parca.endswith("tampon"):  # plastik tampon hasarda çoğunlukla değişir
                    yeni = np.where(u < 0.3, "B", "D") if s != "hafif" else yeni
                eski = durum[parca][m]
                durum[parca][m] = np.where(etkilenen, yeni, eski)
            for pos, parca in enumerate(yap[:len(p_yap)]):
                yapisal[parca][m] = np.maximum(yapisal[parca][m], (u_yapisal[m, pos] < p_yap[pos]).astype(np.int8))
            oran = t_min + u_tramer[m] * (t_max - t_min)
            ilk = np.maximum(year[m], ILK_KAZA_YILI)
            yil = ilk + (u_yil[m] * (REFERANS_YILI - ilk + 1)).astype(int)
            tramer_yil[m] = yil
            # Önce bugünkü tutar (ilan fiyatına oranla), sonra kaza yılının parasına geri çevrilir.
            tramer_tutar[m] = np.round(oran * price[m] / enflasyon_carpani(yil), -2).astype(np.int64)

    # Kazadan bağımsız küçük boyalar (çizik, park hasarı); araç yaşlandıkça artar.
    kozmetik = np.minimum(rng.poisson(0.2 + 0.045 * yas), 3)
    dis_ad = [p for p in DIS_PARCALAR if p != "tavan"]
    for tur in range(3):
        m = kozmetik > tur
        secilen = rng.integers(0, len(dis_ad), size=n)
        u = rng.random(n)
        for pi, parca in enumerate(dis_ad):
            mm = m & (secilen == pi) & (durum[parca] == "O")
            durum[parca][mm] = np.where(u[mm] < 0.6, "L", "B")

    out = pd.DataFrame(durum)
    for p, v in yapisal.items():
        out[p] = v
    out["tramer_yil"] = tramer_yil
    out["tramer_tutar"] = tramer_tutar
    return out


def parca_puani(eks):
    """Dış parça katsayıları × durum çarpanı + yapısal işlem katsayıları."""
    puan = np.zeros(len(eks))
    for p, (_, k) in DIS_PARCALAR.items():
        puan += k * eks[p].map(DURUM_CARPAN).to_numpy(dtype=float)
    for p, (_, k) in YAPISAL.items():
        puan += k * eks[p].to_numpy(dtype=float)
    return puan


def hasar_puani(eks, deger):
    """0–1 hasar puanı (0: hasarsız ve boyasız). deger: aracın piyasa değeri (TL, Aralık 2025)."""
    deger = np.asarray(deger, dtype=float)
    parca = np.minimum(parca_puani(eks) / PARCA_TAVAN, 1.0)
    bugun = bugunku_deger(eks["tramer_tutar"].to_numpy(), eks["tramer_yil"].to_numpy())
    tramer = np.minimum(bugun / np.where(deger > 0, deger, 1.0) / TRAMER_TAVAN, 1.0)
    return PARCA_PAYI * parca + (1 - PARCA_PAYI) * tramer


def _tl(x):
    return f"{x:,.0f} TL".replace(",", ".")


def ekspertiz_ozeti(r):
    """Bir ilanın ekspertiz satırından kısa Türkçe özet (ağır parçalar önce)."""
    sirali = sorted(DIS_PARCALAR, key=lambda p: -DIS_PARCALAR[p][1])
    degisen = [DIS_PARCALAR[p][0] for p in sirali if r[p] == "D"]
    boyali = [DIS_PARCALAR[p][0] for p in sirali if r[p] == "B"]
    lokal = [DIS_PARCALAR[p][0] for p in sirali if r[p] == "L"]
    yap = [YAPISAL[p][0] for p in YAPISAL if r[p]]
    parcalar = []
    if degisen:
        parcalar.append("Değişen: " + ", ".join(degisen))
    if boyali:
        parcalar.append("Boyalı: " + ", ".join(boyali))
    if lokal:
        parcalar.append("Lokal boyalı: " + ", ".join(lokal))
    if yap:
        parcalar.append("İşlemli: " + ", ".join(yap))
    if not parcalar:
        parcalar.append("Boya ve değişen yok")
    if r["tramer_yil"] >= ILK_KAZA_YILI:
        bugun = float(bugunku_deger(r["tramer_tutar"], r["tramer_yil"]))
        parcalar.append(f"Tramer: {int(r['tramer_yil'])}'de {_tl(r['tramer_tutar'])} "
                        f"(bugünün parasıyla ≈ {_tl(round(bugun, -3))})")
    else:
        parcalar.append("Tramer kaydı yok")
    return " · ".join(parcalar)


def ekspertiz_kisa(r):
    """Kart başlığı ve tablo için kısa özet. En fazla iki parça varsa adlarıyla
    ('motor kaputu lokal boyalı'), fazlaysa sayılarla ('1 değişen, 3 boyalı, kaput değişen')."""
    sirali = sorted(DIS_PARCALAR, key=lambda p: -DIS_PARCALAR[p][1])
    parcalar = [(DIS_PARCALAR[p][0].lower(), r[p]) for p in sirali if r[p] != "O"]
    yap = [YAPISAL[p][0].lower() for p in YAPISAL if r[p]]
    if not parcalar and not yap:
        return "hasarsız"
    if len(parcalar) <= 2:
        bas = [f"{ad} {DURUM_AD[d]}" for ad, d in parcalar]
    else:
        kodlar = [d for _, d in parcalar]
        bas = []
        if kodlar.count("D"):
            bas.append(f"{kodlar.count('D')} değişen")
        if len(kodlar) - kodlar.count("D"):
            bas.append(f"{len(kodlar) - kodlar.count('D')} boyalı")
        if r["kaput"] == "D":
            bas.append("kaput değişen")
    if yap:
        bas.append(", ".join(yap) + " işlemli")
    return ", ".join(bas)

if __name__ == "__main__":
    kok = Path(__file__).resolve().parents[1]
    veri = pd.read_csv(kok / "data/processed/arac_temiz_v3.csv", usecols=["year", "km", "price"])
    eks = ekspertiz_uret(veri)
    hedef = kok / "data/processed/ekspertiz_sentetik.csv"
    eks.to_csv(hedef, index=False)
    kod = eks[list(DIS_PARCALAR)].to_numpy()
    print(f"{hedef.name}: {len(eks):,} satır")
    print(f"ilan başına değişen {(kod == 'D').sum(1).mean():.2f}, boyalı+lokal {np.isin(kod, ['B', 'L']).sum(1).mean():.2f}")
    print(f"tramer kayıtlı %{(eks['tramer_yil'] > 0).mean() * 100:.1f}, yapısal işlemli "
          f"%{(eks[list(YAPISAL)].sum(axis=1) > 0).mean() * 100:.1f}")
