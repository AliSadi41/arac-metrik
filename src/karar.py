"""
karar.py — Çok kriterli karar desteği (AHP ağırlıkları, TOPSIS sıralaması).

Saf numpy; Streamlit'e bağımlı değildir.
"""

import numpy as np

KRITERLER = ["Fiyat", "Km", "Yaş", "Adil fiyat farkı"]
YONLER = [-1, -1, -1, 1]  # -1: maliyet (düşük iyi), +1: fayda (yüksek iyi)

# Saaty rastgele tutarlılık indeksi (n -> RI)
RI = {1: 0.0, 2: 0.0, 3: 0.58, 4: 0.90, 5: 1.12}


def ahp_matris(cevaplar, n=4):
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
    ri = RI.get(n, 1.12)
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
    norm = np.where(norm == 0, 1.0, norm)
    N = X / norm
    V = N * w
    ideal = np.where(yon > 0, V.max(axis=0), V.min(axis=0))
    negatif_ideal = np.where(yon > 0, V.min(axis=0), V.max(axis=0))
    d_arti = np.sqrt(((V - ideal) ** 2).sum(axis=1))
    d_eksi = np.sqrt(((V - negatif_ideal) ** 2).sum(axis=1))
    toplam = d_arti + d_eksi
    skor = np.where(toplam == 0, 1.0, d_eksi / np.where(toplam == 0, 1.0, toplam))
    return {"skor": skor, "normalize": N, "agirlikli": V, "ideal": ideal,
            "negatif_ideal": negatif_ideal, "d_arti": d_arti, "d_eksi": d_eksi}
