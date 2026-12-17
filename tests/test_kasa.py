import pandas as pd

from kasa import CP, HB, MPV, SD, SW, dort_ceker_sutunu, kasa_sutunu


def _df(satirlar):
    return pd.DataFrame(satirlar, columns=["brand", "model", "variant"])


def test_paket_adi_kasayi_belirler():
    df = _df([("audi", "a3", "A3 Sedan 1.6 TDI"), ("audi", "a3", "A3 Sportback 35 TFSI"),
              ("audi", "a4", "2.0 TDI Avant"), ("bmw", "3", "320i Touring"), ("bmw", "4", "420i Gran Coupe"),
              ("bmw", "2", "218i Active Tourer"), ("bmw", "z", "Z4 sDrive20i Roadster")])
    assert list(kasa_sutunu(df)) == [SD, HB, SW, SW, SD, MPV, CP]


def test_paket_adinda_kasa_yoksa_en_yaygin_kasa():
    df = _df([("fiat", "egea", "1.3 Multijet Easy"), ("volkswagen", "golf", "1.6 TDI Comfortline"),
              ("mazda", "3", "1.6 Touring")])  # Mazda'da Touring donanım adı, station wagon değil
    assert list(kasa_sutunu(df)) == [SD, HB, HB]


def test_dort_ceker():
    df = _df([("bmw", "5", "520d xDrive"), ("audi", "a6", "2.0 TDI quattro"), ("bmw", "5", "520i M Sport"),
              ("tesla", "model", "Long Range (Legacy)"), ("tesla", "model", "RWD (Legacy)")])
    assert list(dort_ceker_sutunu(df)) == [True, True, False, True, False]
