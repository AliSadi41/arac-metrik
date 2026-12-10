import numpy as np
import pandas as pd
import pytest

from karar import adaylari_filtrele, ahp_agirliklar, ahp_matris, karar_matrisi, topsis


def test_esit_karsilastirma_esit_agirlik():
    r = ahp_agirliklar(ahp_matris({}, 4))
    assert np.allclose(r["agirlik"], 0.25)
    assert r["cr"] == pytest.approx(0, abs=1e-9)


def test_tutarli_matris_agirligi_geri_verir():
    w = np.array([0.4, 0.3, 0.2, 0.1])
    A = w[:, None] / w[None, :]
    r = ahp_agirliklar(A)
    assert np.allclose(r["agirlik"], w, atol=1e-6)
    assert r["lambda_max"] == pytest.approx(4, abs=1e-6)
    assert 0 <= r["cr"] < 1e-6


def test_tutarsiz_matris_yuksek_cr():
    # 1>2 (9), 2>3 (9), ama 3>1 (9): döngüsel tercih
    A = ahp_matris({(0, 1): 9, (1, 2): 9, (0, 2): 1/9, (0, 3): 1, (1, 3): 1, (2, 3): 1})
    assert ahp_agirliklar(A)["cr"] > 0.10


def test_ahp_matris_karsiliklilik():
    A = ahp_matris({(0, 1): 3})
    assert A[0, 1] == 3 and A[1, 0] == pytest.approx(1/3) and A[2, 2] == 1


def test_topsis_baskin_alternatif():
    X = np.array([[1, 1], [2, 2], [3, 3]], float)
    r = topsis(X, np.array([0.5, 0.5]), [1, 1])
    assert r["skor"][2] == pytest.approx(1) and r["skor"][0] == pytest.approx(0)
    assert r["skor"][1] == pytest.approx(0.5)


def test_topsis_maliyet_yonu_tersine_cevirir():
    X = np.array([[1, 1], [2, 2], [3, 3]], float)
    assert np.argmax(topsis(X, np.array([0.5, 0.5]), [-1, -1])["skor"]) == 0


def test_topsis_sabit_sutun_nan_uretmez():
    X = np.array([[100, 5], [200, 5], [300, 5]], float)
    r = topsis(X, np.array([0.5, 0.5]), [-1, -1])
    assert not np.isnan(r["skor"]).any() and np.argmax(r["skor"]) == 0


def test_topsis_tek_aday():
    r = topsis(np.array([[100, 5, 3, 0.1]], float), np.full(4, 0.25), [-1, -1, -1, 1])
    assert r["skor"].shape == (1,) and not np.isnan(r["skor"]).any()


def test_topsis_negatif_fayda_degerleri():
    # adil fiyat farkı negatif olabilir; vektör normalizasyonu işareti korumalı
    X = np.array([[-0.2], [0.0], [0.3]], float)
    assert np.argmax(topsis(X, np.array([1.0]), [1])["skor"]) == 2


def test_filtre_bos_sonuc():
    df = pd.DataFrame({"brand": ["bmw"], "price": [2_000_000], "year": [2015], "km": [100_000], "yakit_tipi": ["Dizel"]})
    assert adaylari_filtrele(df, 1_000_000, [], 2000, 2025, 300_000, []).empty


def test_filtre_marka_ve_yakit():
    df = pd.DataFrame({"brand": ["bmw", "fiat", "fiat"], "price": [500_000]*3, "year": [2015]*3,
                       "km": [100_000]*3, "yakit_tipi": ["Dizel", "Dizel", "Benzin"]})
    out = adaylari_filtrele(df, 1_000_000, ["fiat"], 2000, 2025, 300_000, ["Dizel"])
    assert list(out["brand"]) == ["fiat"] and list(out["yakit_tipi"]) == ["Dizel"]


def test_filtre_ornekleme_sinir():
    df = pd.DataFrame({"brand": ["fiat"]*50, "price": [1]*50, "year": [2015]*50, "km": [1]*50, "yakit_tipi": ["Dizel"]*50})
    assert len(adaylari_filtrele(df, 10, [], 2000, 2025, 10, [], n_max=10)) == 10


def test_karar_matrisi_supheli_eler():
    a = pd.DataFrame({"price": [300_000, 900_000], "km": [1, 2], "yas": [5, 6], "tahmin": [1_000_000, 1_000_000]})
    df, X = karar_matrisi(a)
    assert len(df) == 1 and X.shape == (1, 4)
    assert df["adil_fark"].iloc[0] == pytest.approx(0.1)


def test_topsis_sutun_normu_tum_adaylar_uzerinden():
    # sütun 0: √(3²+0²+4²)=5 ; sütun 1: √(0²+0²+0²)=0 → payda 1
    t = topsis([[3, 0], [0, 0], [4, 0]], [0.5, 0.5], [1, 1])
    assert np.allclose(t["norm"], [5.0, 1.0])
    assert np.allclose(t["normalize"][:, 0], [0.6, 0.0, 0.8])
