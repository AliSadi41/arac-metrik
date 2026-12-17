import numpy as np
import pandas as pd
import pytest

from hasar import DIS_PARCALAR, YAPISAL

from karar import (ADIL_FARK_DOYUM, SUPHELI_ESIK, aday_konumu, adaylari_filtrele, adaylari_filtrele_sayili,
                   agirlik_kaydir, ahp_agirliklar, ahp_matris, birinciyle_fark, duyarlilik, karar_matrisi, topsis,
                   uzaklik_katkilari, KRITERLER, RI, YONLER)



def _eks(a):
    """Testteki adaylara hasarsız (boyasız, tramersiz) sentetik ekspertiz sütunları ekler."""
    for p in DIS_PARCALAR:
        a[p] = "O"
    for p in YAPISAL:
        a[p] = 0
    a["tramer_yil"] = 0
    a["tramer_tutar"] = 0
    return a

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
    A = ahp_matris({(0, 1): 9, (1, 2): 9, (0, 2): 1/9, (0, 3): 1, (1, 3): 1, (2, 3): 1}, 4)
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
    df, X = karar_matrisi(_eks(a))
    assert len(df) == 1 and X.shape == (1, 5)
    assert df["adil_fark"].iloc[0] == pytest.approx(0.1)


def test_topsis_sutun_normu_tum_adaylar_uzerinden():
    # sütun 0: √(3²+0²+4²)=5 ; sütun 1: √(0²+0²+0²)=0 → payda 1
    t = topsis([[3, 0], [0, 0], [4, 0]], [0.5, 0.5], [1, 1])
    assert np.allclose(t["norm"], [5.0, 1.0])
    assert np.allclose(t["normalize"][:, 0], [0.6, 0.0, 0.8])


def test_supheli_esik_yuzde_25():
    assert SUPHELI_ESIK == 0.25
    a = pd.DataFrame({"price": [740_000, 760_000], "km": [1, 2], "yas": [5, 6], "tahmin": [1_000_000, 1_000_000]})
    df, _ = karar_matrisi(_eks(a))  # 0.26 elenir, 0.24 kalır
    assert list(df["price"]) == [760_000]


def test_adil_fark_doyum_noktasinda_kirpilir():
    assert ADIL_FARK_DOYUM == 0.15
    a = pd.DataFrame({"price": [800_000, 900_000], "km": [1, 2], "yas": [5, 6], "tahmin": [1_000_000, 1_000_000]})
    df, X = karar_matrisi(_eks(a))
    assert list(df["adil_fark"].round(2)) == [0.20, 0.10]  # tabloda gerçek değer kalır
    assert np.allclose(X[:, 3], [0.15, 0.10])               # karar matrisinde %15'de doyar


def test_filtre_sayili_orneklem_oncesi_sayiyi_verir():
    df = pd.DataFrame({"brand": ["fiat"]*50, "price": [1]*50, "year": [2015]*50, "km": [1]*50, "yakit_tipi": ["Dizel"]*50})
    out, n = adaylari_filtrele_sayili(df, 10, [], 2000, 2025, 10, [], n_max=10)
    assert n == 50 and len(out) == 10
    assert out.index.equals(adaylari_filtrele(df, 10, [], 2000, 2025, 10, [], n_max=10).index)


def test_agirlik_kaydir_toplam_bir_ve_oran_korunur():
    w = np.array([0.4, 0.3, 0.2, 0.1])
    y = agirlik_kaydir(w, 0, 0.10)
    assert y.sum() == pytest.approx(1)
    assert y[0] == pytest.approx(0.44)
    assert y[1] / y[2] == pytest.approx(1.5)  # diğerlerinin oranı değişmez


def test_agirlik_kaydir_tek_kriter_tum_agirlik():
    y = agirlik_kaydir(np.array([1.0, 0.0]), 0, -0.2)
    assert y.sum() == pytest.approx(1) and y[0] == pytest.approx(0.8) and y[1] == pytest.approx(0.2)


def test_duyarlilik_baskin_aday_her_senaryoda_ayni():
    # 3. aday her ölçütte en iyi: hiçbir ağırlık değişimi sıralamayı bozmamalı
    X = np.array([[3, 3], [2, 2], [1, 1]], float)
    d = duyarlilik(X, np.array([0.5, 0.5]), [-1, -1], oranlar=(-0.2, 0.2))
    assert len(d) == 4
    assert set(d.columns) >= {"Kriter", "Değişim", "Yeni ağırlık", "En iyi aynı", "İlk 3 ortak"}
    assert d["En iyi aynı"].all() and (d["İlk 3 ortak"] == 3).all()


def test_duyarlilik_degisen_en_iyiyi_yakalar():
    # A ucuz ama çok km'li, B pahalı ama az km'li; fiyat ağırlığı düşünce en iyi değişir
    X = np.array([[100, 200], [200, 100]], float)
    d = duyarlilik(X, np.array([0.52, 0.48]), [-1, -1], oranlar=(-0.2,), kriterler=["Fiyat", "Km"])
    assert not d[d["Kriter"] == "Fiyat"].iloc[0]["En iyi aynı"]


def test_aday_konumu_maliyet_ve_fayda():
    X = np.array([[100, 0.3], [200, 0.1], [300, 0.2], [400, 0.0]], float)
    assert np.allclose(aday_konumu(X, 0, [-1, 1]), [1.0, 1.0])  # diğer 3'ünü de geçer
    assert np.allclose(aday_konumu(X, 2, [-1, 1]), [1/3, 2/3])


def test_aday_konumu_tek_aday():
    assert np.allclose(aday_konumu(np.array([[1.0, 2.0]]), 0, [-1, 1]), [1.0, 1.0])


def test_agirlik_kaydir_bir_ustune_cikmaz():
    y = agirlik_kaydir(np.array([0.9, 0.1]), 0, 0.2)
    assert y[0] == pytest.approx(1.0) and y[1] == pytest.approx(0.0)


def test_aday_konumu_esitlik_gecmek_sayilmaz():
    X = np.array([[100.0], [100.0], [200.0]])
    assert np.allclose(aday_konumu(X, 0, [-1]), [0.5])  # eşit olanı geçmez, pahalı olanı geçer


def test_ri_tablosu_on_olcute_kadar():
    assert RI[5] == 1.12 and RI[6] == 1.24 and RI[10] == 1.49


def test_karar_matrisi_hasar_sutunu():
    a = _eks(pd.DataFrame({"price": [900_000, 900_000], "km": [1, 1], "yas": [5, 5],
                           "tahmin": [1_000_000, 1_000_000]}))
    a.loc[1, "kaput"] = "D"
    df, X = karar_matrisi(a)
    assert X[0, KRITERLER.index("Hasar")] == 0 and X[1, KRITERLER.index("Hasar")] > 0


def test_topsis_diger_her_sey_esitken_hasarli_geride():
    a = _eks(pd.DataFrame({"price": [900_000, 900_000, 800_000], "km": [50_000, 50_000, 90_000],
                           "yas": [5, 5, 8], "tahmin": [1_000_000, 1_000_000, 900_000]}))
    a.loc[0, "sase"] = 1
    df, X = karar_matrisi(a)
    skor = topsis(X, np.full(5, 0.2), YONLER)["skor"]
    assert skor[1] > skor[0]


def test_birinciyle_fark_kaybedilen_kriteri_bulur():
    X = np.array([[1.0, 1.0], [1.0, 5.0]])  # 2. aday yalnız 2. kriterde kötü (ikisi de maliyet)
    t = topsis(X, [0.5, 0.5], [-1, -1])
    fark = birinciyle_fark(t, 1, 0)
    assert fark[1] > 0 and fark[0] == pytest.approx(0)
    assert np.allclose(uzaklik_katkilari(t).sum(axis=1), t["d_arti"] ** 2)


def test_filtre_model_yalniz_secilen_markayi_daraltir():
    df = pd.DataFrame({"brand": ["bmw", "bmw", "audi"], "model": ["5", "3", "a4"], "price": [1] * 3,
                       "year": [2015] * 3, "km": [1] * 3, "yakit_tipi": ["Dizel"] * 3})
    out, _ = adaylari_filtrele_sayili(df, 10, ["bmw", "audi"], 2000, 2025, 10, [], modeller=["bmw/5"])
    assert sorted(out["model"]) == ["5", "a4"]  # BMW'de yalnız 5, Audi'de hepsi


def test_filtre_kasa_ve_dort_ceker():
    df = pd.DataFrame({"brand": ["bmw"] * 3, "model": ["5"] * 3, "price": [1] * 3, "year": [2015] * 3,
                       "km": [1] * 3, "yakit_tipi": ["Dizel"] * 3,
                       "kasa": ["Sedan", "Station wagon", "Sedan"], "dort_ceker": [True, False, False]})
    out, _ = adaylari_filtrele_sayili(df, 10, [], 2000, 2025, 10, [], kasalar=["Sedan"], dort_ceker=True)
    assert len(out) == 1 and out["dort_ceker"].iloc[0]
