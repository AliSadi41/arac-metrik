import numpy as np
import pandas as pd
import pytest

from hasar import (DIS_PARCALAR, ENFLASYON, ILK_KAZA_YILI, REFERANS_YILI, YAPISAL, bugunku_deger,
                   ekspertiz_kisa, ekspertiz_ozeti, ekspertiz_uret, enflasyon_carpani, hasar_puani,
                   parca_puani)


def _ornek_veri(n=20_000, tohum=0):
    rng = np.random.default_rng(tohum)
    return pd.DataFrame({"year": rng.integers(1995, 2026, n), "km": rng.integers(0, 300_000, n),
                         "price": rng.integers(300_000, 3_000_000, n)})


def _bos(n=1):
    eks = pd.DataFrame({p: ["O"] * n for p in DIS_PARCALAR})
    for p in YAPISAL:
        eks[p] = 0
    eks["tramer_yil"] = 0
    eks["tramer_tutar"] = 0
    return eks


def test_enflasyon_tablosu_eksiksiz():
    assert sorted(ENFLASYON) == list(range(2005, REFERANS_YILI + 1))
    assert all(v > 0 for v in ENFLASYON.values())


def test_hocanin_ornegi_2008_tutari_2015ten_buyuk():
    b2008, b2015 = bugunku_deger(30_000, 2008), bugunku_deger(30_000, 2015)
    assert b2008 > b2015 > 30_000


def test_kaza_yili_carpani_yarim_yil():
    # 2025'teki kaza: yılın yarısı kadar enflasyon
    assert enflasyon_carpani(2025) == pytest.approx(np.sqrt(1 + ENFLASYON[2025] / 100))
    assert enflasyon_carpani(2024) == pytest.approx(
        np.sqrt(1 + ENFLASYON[2024] / 100) * (1 + ENFLASYON[2025] / 100))


def test_kayitsiz_tramer_sifir():
    assert bugunku_deger(0, 0) == 0


def test_ayni_tohum_ayni_ekspertiz():
    v = _ornek_veri(2_000)
    pd.testing.assert_frame_equal(ekspertiz_uret(v), ekspertiz_uret(v))


def test_uretim_kurallari():
    v = _ornek_veri()
    eks = ekspertiz_uret(v)
    assert len(eks) == len(v)
    kod = eks[list(DIS_PARCALAR)].to_numpy()
    assert set(np.unique(kod)) <= {"O", "L", "B", "D"}
    kayit = eks["tramer_yil"] > 0
    yil = eks.loc[kayit, "tramer_yil"]
    assert (yil >= np.maximum(v.loc[kayit, "year"], ILK_KAZA_YILI)).all() and (yil <= REFERANS_YILI).all()
    assert (eks.loc[kayit, "tramer_tutar"] > 0).all() and (eks.loc[~kayit, "tramer_tutar"] == 0).all()
    # yapısal işlem yalnız kazalı araçta
    assert (eks.loc[~kayit, list(YAPISAL)].sum(axis=1) == 0).all()
    # ortalamalar hedefe yakın (Daştan 2016 ilan örneklemi: ~1,1 boyalı, ~0,2 değişen)
    assert 0.6 < np.isin(kod, ["B", "L"]).sum(axis=1).mean() < 1.8
    assert 0.1 < (kod == "D").sum(axis=1).mean() < 0.5


def test_yasli_arac_daha_sik_kazali():
    v = _ornek_veri(40_000)
    eks = ekspertiz_uret(v)
    kayit = eks["tramer_yil"] > 0
    assert kayit[v["year"] <= 2012].mean() > kayit[v["year"] >= 2022].mean()


def test_parca_katsayilari():
    eks = _bos(5)
    eks.loc[0, "kaput"] = "D"
    eks.loc[1, "tavan"] = "D"
    eks.loc[2, "on_tampon"] = "D"
    eks.loc[3, "kaput"] = "B"
    eks.loc[4, "kaput"] = "L"
    assert list(parca_puani(eks)) == [6, 5, 0, 3, 1.5]


def test_hasar_puani_sinirlar():
    eks = _bos(3)
    eks.loc[1, "kaput"] = "D"
    for p in DIS_PARCALAR:
        eks.loc[2, p] = "D"
    for p in YAPISAL:
        eks.loc[2, p] = 1
    eks.loc[2, ["tramer_yil", "tramer_tutar"]] = [2010, 10_000_000]
    h = hasar_puani(eks, [1_000_000] * 3)
    assert h[0] == 0 and 0 < h[1] < 1 and h[2] == pytest.approx(1.0)


def test_ayni_parcada_eski_kaza_daha_agir():
    eks = _bos(2)
    eks["kaput"] = "D"
    eks["tramer_tutar"] = 30_000
    eks["tramer_yil"] = [2008, 2015]
    h = hasar_puani(eks, [3_000_000, 3_000_000])
    assert h[0] > h[1]


def test_ozetler():
    eks = _bos(2)
    eks.loc[1, ["kaput", "sol_on_kapi"]] = ["D", "B"]
    eks.loc[1, "sase"] = 1
    eks.loc[1, ["tramer_yil", "tramer_tutar"]] = [2008, 30_000]
    assert ekspertiz_kisa(eks.iloc[0]) == "hasarsız"
    assert ekspertiz_kisa(eks.iloc[1]) == "motor kaputu değişen, sol ön kapı boyalı, şase işlemli"
    eks.loc[1, ["tavan", "bagaj"]] = ["B", "L"]
    assert ekspertiz_kisa(eks.iloc[1]) == "1 değişen, 3 boyalı, kaput değişen, şase işlemli"
    oz = ekspertiz_ozeti(eks.iloc[1])
    assert "Değişen: Motor kaputu" in oz and "Şase" in oz and "2008'de 30.000 TL" in oz
    assert "Tramer kaydı yok" in ekspertiz_ozeti(eks.iloc[0])


def test_ekspertiz_karti_parca_renkleri():
    from ekspertiz_karti import RENK, kart_html, sema_svg
    r = {c: "O" for c in ["kaput", "tavan", "sol_on_camurluk", "sag_on_camurluk", "sol_on_kapi", "sag_on_kapi",
                          "sol_arka_kapi", "sag_arka_kapi", "sol_arka_camurluk", "sag_arka_camurluk", "bagaj",
                          "on_tampon", "arka_tampon"]}
    r.update({c: 0 for c in ["sase", "direk", "gogus", "podye", "havuz", "marspiyel"]})
    r.update(kaput="D", tramer_yil=2015, tramer_tutar=30_000)
    svg = sema_svg(r)
    assert svg.count(RENK["D"]) == 1 and "Motor kaputu: değişen" in svg
    html = kart_html(r, "Fiat Egea (2024)", "17.000 km", "100", 760_000, 950_000, 0.2, "95", 0.15)
    assert "1 parçada işlem" in html and "TRAMER 2015" in html and "teyit et" in html
