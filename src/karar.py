"""
karar.py — Çok kriterli karar desteği (AHP ağırlıkları, TOPSIS sıralaması).

numpy + pandas; Streamlit'e bağımlı değildir.
"""

import numpy as np
import pandas as pd

from hasar import hasar_puani

KRITERLER = ["Fiyat", "Km", "Yaş", "Adil fiyat farkı", "Hasar"]
YONLER = [-1, -1, -1, 1, -1]  # -1: maliyet (düşük iyi), +1: fayda (yüksek iyi)
ADIL = KRITERLER.index("Adil fiyat farkı")

# Saaty rastgele tutarlılık indeksi (n -> RI)
RI = {1: 0.0, 2: 0.0, 3: 0.58, 4: 0.90, 5: 1.12, 6: 1.24, 7: 1.32, 8: 1.41, 9: 1.45, 10: 1.49}


def ahp_matris(cevaplar, n=len(KRITERLER)):
    """İkili karşılaştırma matrisi. cevaplar: {(i, j): a_ij} (i<j, Saaty 1/9..9).
    Diyagonal 1, a_ji = 1/a_ij; verilmeyen çiftler 1 (eşit)."""
    A = np.ones((n, n))
    for (i, j), a in cevaplar.items():
        A[i, j] = a
        A[j, i] = 1.0 / a
    return A


def ahp_agirliklar(A):
    """Satırların geometrik ortalamasından ağırlık; λmax, CI ve CR (CR > 0.10 tutarsız)."""
    A = np.asarray(A, dtype=float)
    n = A.shape[0]
    g = np.exp(np.log(A).mean(axis=1))
    w = g / g.sum()
    lambda_max = float(np.mean((A @ w) / w))
    ci = (lambda_max - n) / (n - 1) if n > 1 else 0.0
    ri = RI[n]
    cr = max(ci / ri, 0.0) if ri > 0 else 0.0
    return {"agirlik": w, "lambda_max": lambda_max, "ci": float(ci), "cr": float(cr)}


def topsis(X, w, yonler):
    """TOPSIS sıralaması. X: (aday, kriter); w: ağırlıklar; yonler: -1 maliyet / +1 fayda.
    Vektör normalizasyonu (işaret korunur; sütun normu 0 ise payda 1).
    skor 0–1 (1 = ideale en yakın); d_arti + d_eksi == 0 olan satırda skor 1.0."""
    X = np.asarray(X, dtype=float)
    w = np.asarray(w, dtype=float)
    yon = np.asarray(yonler, dtype=float)
    norm = np.sqrt((X ** 2).sum(axis=0))
    norm = np.where(norm == 0, 1.0, norm)  # sıfır normlu sütunda payda 1
    N = X / norm
    V = N * w
    ideal = np.where(yon > 0, V.max(axis=0), V.min(axis=0))
    negatif_ideal = np.where(yon > 0, V.min(axis=0), V.max(axis=0))
    d_arti = np.sqrt(((V - ideal) ** 2).sum(axis=1))
    d_eksi = np.sqrt(((V - negatif_ideal) ** 2).sum(axis=1))
    toplam = d_arti + d_eksi
    skor = np.where(toplam == 0, 1.0, d_eksi / np.where(toplam == 0, 1.0, toplam))
    return {"skor": skor, "normalize": N, "agirlikli": V, "ideal": ideal,
            "negatif_ideal": negatif_ideal, "d_arti": d_arti, "d_eksi": d_eksi,
            "norm": norm}


N_MAX = 20_000
# Piyasa değerinin bu orandan fazla altındaki ilanlar şüpheli (muhtemel hatalı fiyat) sayılır.
# Tüm veride ilanların %99'u en fazla %26 altında; %25 üstü ≈ %1,2 (2.933 ilan).
SUPHELI_ESIK = 0.25
# Doyum noktası: piyasa değerinin bundan fazla altında olmak ek fayda sayılmaz. Aksi halde
# TOPSIS her zaman şüpheli eşiğe en yakın (en riskli) ilanı öne çıkarır.
ADIL_FARK_DOYUM = 0.15


def adaylari_filtrele_sayili(df, butce, markalar, yil_min, yil_max, km_max, yakitlar, n_max=N_MAX,
                             modeller=(), kasalar=(), dort_ceker=False):
    """Kullanıcı kısıtlarına uyan ilanlar ve örneklemeden önceki sayıları: (adaylar, n_toplam).
    Boş markalar/yakitlar/modeller/kasalar = filtre yok. modeller "marka/model" anahtarlarıdır;
    model seçilen markada yalnız o modeller, model seçilmeyen markada bütün modeller kalır.
    Sonuç n_max'ı aşarsa sabit tohumla örneklenir."""
    m = (df["price"] <= butce) & df["year"].between(yil_min, yil_max) & (df["km"] <= km_max)
    if markalar:
        m &= df["brand"].isin(markalar)
    if modeller:
        secili_markalar = {k.split("/", 1)[0] for k in modeller}
        anahtar = df["brand"] + "/" + df["model"]
        m &= ~df["brand"].isin(secili_markalar) | anahtar.isin(modeller)
    if yakitlar:
        m &= df["yakit_tipi"].isin(yakitlar)
    if kasalar:
        m &= df["kasa"].isin(kasalar)
    if dort_ceker:
        m &= df["dort_ceker"].astype(bool)
    out = df[m]
    n_toplam = len(out)
    if n_toplam > n_max:
        out = out.sample(n_max, random_state=42)
    return out, n_toplam


def adaylari_filtrele(df, butce, markalar, yil_min, yil_max, km_max, yakitlar, n_max=N_MAX):
    """adaylari_filtrele_sayili ile aynı, yalnızca adayları döndürür."""
    return adaylari_filtrele_sayili(df, butce, markalar, yil_min, yil_max, km_max, yakitlar, n_max)[0]


def karar_matrisi(adaylar):
    """Adil fiyat farkını (tahmin-fiyat)/tahmin ve hasar puanını ekler, SUPHELI_ESIK üstü
    şüpheli ilanları atar. adaylar sentetik ekspertiz sütunlarını (hasar.py) içermelidir.
    Döner: (df, X); X sütunları KRITERLER sırasında: price, km, yas, adil_fark, hasar.
    df'te gerçek adil_fark kalır; X'te adil fark ADIL_FARK_DOYUM'da kırpılır."""
    df = adaylar.copy()
    df["adil_fark"] = (df["tahmin"] - df["price"]) / df["tahmin"]
    df = df[df["adil_fark"] <= SUPHELI_ESIK].reset_index(drop=True)
    df["hasar"] = hasar_puani(df, df["tahmin"].to_numpy()) if len(df) else 0.0
    X = df[["price", "km", "yas", "adil_fark", "hasar"]].to_numpy(dtype=float)
    X[:, ADIL] = np.minimum(X[:, ADIL], ADIL_FARK_DOYUM)
    return df, X


def agirlik_kaydir(w, k, oran):
    """k. ağırlığı (1+oran) katına çeker (0–1 arasında); kalan ağırlık diğerlerine
    eski oranları korunarak dağıtılır. Toplam 1 kalır."""
    w = np.asarray(w, dtype=float)
    yeni_k = float(np.clip(w[k] * (1 + oran), 0.0, 1.0))
    digerleri = np.delete(np.arange(len(w)), k)
    kalan_eski = w[digerleri].sum()
    y = np.empty_like(w)
    y[k] = yeni_k
    if kalan_eski > 0:
        y[digerleri] = w[digerleri] * (1 - yeni_k) / kalan_eski
    else:
        y[digerleri] = (1 - yeni_k) / len(digerleri)
    return y


def duyarlilik(X, w, yonler, oranlar=(-0.2, -0.1, 0.1, 0.2), kriterler=None):
    """Duyarlılık analizi: her kriterin ağırlığı oranlar kadar değiştirilip TOPSIS yeniden
    çalıştırılır. Her senaryo için en iyi ilanın ve ilk 3'ün değişip değişmediğini döndürür."""
    if kriterler is None:
        kriterler = KRITERLER if len(w) == len(KRITERLER) else [f"K{i + 1}" for i in range(len(w))]
    taban = np.argsort(-topsis(X, w, yonler)["skor"], kind="stable")
    satirlar = []
    for k, ad in enumerate(kriterler):
        for oran in oranlar:
            y = agirlik_kaydir(w, k, oran)
            sira = np.argsort(-topsis(X, y, yonler)["skor"], kind="stable")
            satirlar.append({
                "Kriter": ad, "Değişim": oran, "Yeni ağırlık": y[k],
                "En iyi aynı": bool(sira[0] == taban[0]),
                "İlk 3 ortak": len(set(sira[:3]) & set(taban[:3])),
            })
    return pd.DataFrame(satirlar)


def aday_konumu(X, idx, yonler):
    """Her kriterde idx. adayın diğer adayların yüzde kaçından daha iyi olduğu (0–1).
    Maliyet kriterinde düşük, fayda kriterinde yüksek değer iyidir. Tek adayda 1."""
    X = np.asarray(X, dtype=float)
    n = X.shape[0]
    if n <= 1:
        return np.ones(X.shape[1])
    yon = np.asarray(yonler, dtype=float)
    x = X[idx]
    daha_iyi = np.where(yon > 0, X < x, X > x)  # bu aday hangi satırlardan iyi
    return daha_iyi.sum(axis=0) / (n - 1)


def uzaklik_katkilari(t):
    """TOPSIS sonucundan her adayın ideale uzaklığına (d⁺²) her kriterin katkısı: (aday, kriter)."""
    return (t["agirlikli"] - t["ideal"]) ** 2


def birinciyle_fark(t, idx, birinci):
    """idx. adayın birinciye göre her kriterde ideale ne kadar fazla uzak olduğu (pozitif: geride).
    En büyük pozitif değer, adayın birinciye en çok kaybettiği kriterdir."""
    k = uzaklik_katkilari(t)
    return k[idx] - k[birinci]
