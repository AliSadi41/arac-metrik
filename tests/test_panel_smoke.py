import os
from pathlib import Path

from streamlit.testing.v1 import AppTest

PANEL = str(Path(__file__).resolve().parents[1] / "app" / "panel.py")

BOS = "Bu kriterlere uyan ilan bulunamadı"

# Aşağıdaki testler tam görünümü (ikili karşılaştırmalar, yöntem adımları) sınar; sade görünüm sonda.
os.environ["OTOPULS_TAM"] = "1"


def _ac(adim=1, **durum):
    """Paneli karar sihirbazının verilen adımında açar; durum = oturum değerleri (k0_butce vb.)."""
    at = AppTest.from_file(PANEL, default_timeout=120)
    at.session_state["k0_adim"] = adim
    for k, v in durum.items():
        at.session_state[k] = v
    return at.run()


def _uyarilar(at):
    return [w.value for w in at.warning]


def test_panel_hatasiz_acilir():
    at = _ac()
    assert not at.exception
    assert len(at.tabs) == 5  # 3 üst bölüm + gösterilen 2 analiz sekmesi


def test_her_adim_hatasiz_acilir():
    for adim in (1, 2, 3, 4):
        at = _ac(adim)
        assert not at.exception, adim


def test_adim1_uyan_ilan_sayisi_gosterilir():
    at = _ac(1)
    assert not any(BOS in u for u in _uyarilar(at))
    assert any("ilan var" in b.value for b in at.info)


def test_varsayilanlar_sonuc_verir():
    at = _ac(2)
    assert any("tutarlı" in s.value for s in at.success)
    at = _ac(3)
    assert not any(BOS in u for u in _uyarilar(at))
    assert len(at.dataframe) >= 1


def test_asiri_dusuk_butce_bos_uyari():
    at = _ac(1)
    at.number_input(key="k0_butce").set_value(50_000).run()
    assert not at.exception
    assert any(BOS in u for u in _uyarilar(at))
    at = _ac(3, k0_butce=50_000)
    assert not at.exception
    assert any(BOS in u for u in _uyarilar(at))


def test_dongusel_tercih_cr_uyarisi():
    at = _ac(2)
    # Fiyat > Km, Km > Yaş, Yaş > Fiyat (döngü)
    at.select_slider(key="k0_ahp_0_1").set_value("9 kat Fiyat önemli")
    at.select_slider(key="k0_ahp_1_2").set_value("9 kat Km önemli")
    at.select_slider(key="k0_ahp_0_2").set_value("9 kat Yaş önemli")
    at.run()
    assert not at.exception
    assert any("tutarsız" in u for u in _uyarilar(at))


def test_az_aday_uyarisi_ama_sonuc_gosterilir():
    at = _ac(3, k0_butce=400_000)  # varsayılan filtrelerle şüpheliler elendikten sonra 3 aday
    assert not at.exception
    assert any("Yalnızca" in u and "aday ilan" in u for u in _uyarilar(at))
    assert not any(BOS in u for u in _uyarilar(at))
    assert len(at.dataframe) >= 1


def test_neden_bu_ilan_ve_duyarlilik_gosterilir():
    at = _ac(3)
    assert not at.exception
    assert any("NEDEN BU İLAN" in m.value for m in at.markdown)
    at = _ac(4)
    assert not at.exception
    assert any("duyarlılık analizi" in m.value for m in at.markdown)
    kutular = [b.value for b in at.success] + [b.value for b in at.info]
    assert any("senaryo" in k for k in kutular)


def test_supheli_eleme_notu_gosterilir():
    at = _ac(3)
    assert any("elendi" in c.value for c in at.caption)


def test_ileri_geri_girdileri_korur():
    at = _ac(1)
    at.number_input(key="k0_butce").set_value(800_000).run()
    at.button(key="k0_ileri").click().run()
    assert at.session_state["k0_adim"] == 2
    at.select_slider(key="k0_ahp_0_1").set_value("5 kat Fiyat önemli").run()
    at.button(key="k0_ileri").click().run()
    assert at.session_state["k0_adim"] == 3
    assert not at.exception
    assert at.session_state["k0_butce"] == 800_000
    assert at.session_state["k0_ahp_0_1"] == "5 kat Fiyat önemli"
    assert any("Fiyat %" in c.value and "Fiyat %20" not in c.value for c in at.caption)
    at.button(key="k0_geri").click().run()
    assert at.session_state["k0_adim"] == 2
    assert at.select_slider(key="k0_ahp_0_1").value == "5 kat Fiyat önemli"


def test_hazir_profil_karsilastirmalari_doldurur():
    at = _ac(2)
    assert at.session_state["k0_profil"] == "Dengeli"
    at.radio(key="k0_profil").set_value("En ucuzu olsun").run()
    assert not at.exception
    assert at.session_state["k0_ahp_0_1"] == "5 kat Fiyat önemli"
    assert any("tutarlı" in s.value for s in at.success)
    at.radio(key="k0_profil").set_value("Dengeli").run()
    assert at.session_state["k0_ahp_0_1"] == "Eşit"


def test_elle_ayar_profili_kendim_yapar():
    at = _ac(2)
    at.select_slider(key="k0_ahp_0_1").set_value("3 kat Km önemli").run()
    assert at.session_state["k0_profil"] == "Kendim ayarlayacağım"


def test_sade_gorunum_zor_kismi_gizler(monkeypatch):
    monkeypatch.setenv("OTOPULS_TAM", "0")
    at = _ac(2)
    assert not at.exception
    assert "Kendim ayarlayacağım" not in at.radio(key="k0_profil").options
    assert len(at.select_slider) == 0
    assert not at.success  # tutarlılık (CR) kutusu yok
    at.radio(key="k0_profil").set_value("En ucuzu olsun").run()
    assert at.session_state["k0_ahp_0_1"] == "5 kat Fiyat önemli"  # hesap aynı, yalnızca gizli
    at = _ac(3)
    assert not at.exception
    assert not any("Ağırlıkların" in c.value for c in at.caption)
    assert any("NEDEN BU İLAN" in m.value and "ağırlık %" not in m.value for m in at.markdown)
    at = _ac(4)
    assert not at.exception
    assert len(at.dataframe) == 0
    kutular = [b.value for b in at.success] + [b.value for b in at.info]
    assert any("deneme" in k for k in kutular)


def test_her_profil_tutarli():
    at = _ac(2)
    for profil in ["Dengeli", "En ucuzu olsun", "Az kullanılmış olsun", "Kelepir olsun"]:
        at.radio(key="k0_profil").set_value(profil).run()
        assert not at.exception
        assert any("tutarlı" in s.value for s in at.success), profil


def test_alttaki_ilanlarin_nedeni_ve_ekspertiz_gorunur():
    at = _ac(3)
    assert not at.exception
    metin = " ".join(m.value for m in at.markdown)
    assert any("SIRADAKİLER" in m.value for m in at.markdown)
    assert "Neden 1. değil?" in metin
    assert "Neden 1. değil?" in metin and "Neden 2. sırada?" in metin
    assert "Ekspertiz" in metin and "sentetik" in metin
    assert any(e.label.startswith("2. ") for e in at.expander)


def test_model_kasa_ve_dort_ceker_filtresi():
    at = _ac(1)
    at.number_input(key="k0_butce").set_value(10_000_000).run()
    at.multiselect(key="k0_marka").set_value(["bmw"]).run()
    secenekler = at.multiselect(key="k0_model").options
    assert "5 Serisi" in " ".join(secenekler) and not any("Audi" in s for s in secenekler)
    at.multiselect(key="k0_model").set_value(["bmw/5"]).run()
    at.checkbox(key="k0_4x4").check().run()
    assert not at.exception
    assert any("ilan var" in i.value for i in at.info)
    at.button(key="k0_ileri").click().run()
    at.button(key="k0_ileri").click().run()
    assert not at.exception
    kart = " ".join(m.value for m in at.markdown if "ek-kagit" in m.value)
    assert "BMW 5 Serisi" in kart


def test_oneri_ekspertiz_kagidi():
    at = _ac(3)
    assert not at.exception
    kart = " ".join(m.value for m in at.markdown if "ek-kagit" in m.value)
    assert "EKSPERTİZ" in kart and "<svg" in kart and "TRAMER" in kart
    assert kart.count("<rect") >= 13  # 13 dış parça şemada
