from pathlib import Path

from streamlit.testing.v1 import AppTest

PANEL = str(Path(__file__).resolve().parents[1] / "app" / "panel.py")

BOS = "Bu kriterlere uyan ilan bulunamadı"


def _ac():
    return AppTest.from_file(PANEL, default_timeout=120).run()


def _uyarilar(at):
    return [w.value for w in at.warning]


def test_panel_hatasiz_acilir():
    at = _ac()
    assert not at.exception
    assert len(at.tabs) == 7


def test_varsayilanlar_sonuc_verir():
    at = _ac()
    assert not any(BOS in u for u in _uyarilar(at))
    assert any("tutarlı" in s.value for s in at.success)
    assert len(at.dataframe) >= 1


def test_asiri_dusuk_butce_bos_uyari():
    at = _ac()
    at.number_input(key="k0_butce").set_value(50_000).run()
    assert not at.exception
    assert any(BOS in u for u in _uyarilar(at))


def test_dongusel_tercih_cr_uyarisi():
    at = _ac()
    # Fiyat > Km, Km > Yaş, Yaş > Fiyat (döngü)
    at.select_slider(key="k0_ahp_0_1").set_value("9 kat Fiyat önemli")
    at.select_slider(key="k0_ahp_1_2").set_value("9 kat Km önemli")
    at.select_slider(key="k0_ahp_0_2").set_value("9 kat Yaş önemli")
    at.run()
    assert not at.exception
    assert any("tutarsız" in u for u in _uyarilar(at))


def test_az_aday_uyarisi_ama_sonuc_gosterilir():
    at = _ac()
    at.number_input(key="k0_butce").set_value(400_000).run()  # varsayılan filtrelerle şüpheliler elendikten sonra 3 aday
    assert not at.exception
    assert any("Yalnızca" in u and "aday ilan" in u for u in _uyarilar(at))
    assert not any(BOS in u for u in _uyarilar(at))
    assert len(at.dataframe) >= 1


def test_neden_bu_ilan_ve_duyarlilik_gosterilir():
    at = _ac()
    assert not at.exception
    metinler = [m.value for m in at.markdown]
    assert any("Neden bu ilan?" in m for m in metinler)
    assert any("duyarlılık analizi" in m for m in metinler)
    kutular = [b.value for b in at.success] + [b.value for b in at.info]
    assert any("senaryo" in k for k in kutular)


def test_supheli_eleme_notu_gosterilir():
    at = _ac()
    assert any("elendi" in c.value for c in at.caption)
