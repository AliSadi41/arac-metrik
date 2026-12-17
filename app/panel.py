import json
import os
import sys
from pathlib import Path

import altair as alt
import lightgbm as lgb
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ozellikler import (KM_CAP, REFERANS_YILI, ham_girdiden, lgbm_girdisi,  # noqa: E402
                        model_ozellikleri)
from karar import (ADIL, ADIL_FARK_DOYUM, KRITERLER, N_MAX, SUPHELI_ESIK, YONLER, aday_konumu,  # noqa: E402
                   adaylari_filtrele_sayili, ahp_agirliklar, ahp_matris, birinciyle_fark, duyarlilik,
                   karar_matrisi, topsis)
from hasar import ekspertiz_kisa, ekspertiz_ozeti  # noqa: E402
from kasa import KASALAR, dort_ceker_sutunu, kasa_sutunu  # noqa: E402

MODELS = ROOT / "models"
DATA   = ROOT / "data" / "processed" / "arac_temiz_v3.csv"
EKSPERTIZ = ROOT / "data" / "processed" / "ekspertiz_sentetik.csv"  # src/hasar.py üretir

# ── görünen adlar ────────────────────────────────────────────────────────────
MARKA_AD = {"bmw": "BMW", "mini": "MINI", "seat": "SEAT", "citroen": "Citroën",
            "skoda": "Škoda", "mercedes": "Mercedes-Benz", "volkswagen": "Volkswagen"}
RENK_AD  = {"White": "Beyaz", "Black": "Siyah", "Gray": "Gri", "Silver Gray": "Gümüş Gri",
            "Smoke Gray": "Füme", "Blue": "Mavi", "Navy": "Lacivert", "Red": "Kırmızı",
            "Burgundy": "Bordo", "Brown": "Kahverengi", "Beige": "Bej", "Green": "Yeşil",
            "Yellow": "Sarı", "Champagne": "Şampanya", "Orange": "Turuncu",
            "Turquoise": "Turkuaz", "Purple": "Mor", "Pink": "Pembe"}
OZELLIK_AD = {"brand": "Marka", "model": "Model", "variant": "Varyant", "color": "Renk",
              "city": "Şehir", "yakit_tipi": "Yakıt tipi", "yas": "Yaş",
              "km": "Kilometre", "km_kirpildi": "Kilometre",
              "motor_hacmi": "Motor hacmi", "hacim_yok": "Motor hacmi"}

RENK_FIRSAT = {
    "Harika Fırsat 🔥": "#1a7a4a",
    "İyi Fırsat ✅":    "#2d8f5a",
    "Piyasa Fiyatı ⚖️": "#6b7280",
    "Biraz Pahalı ⚠️":  "#c97a10",
    "Pahalı ❌":         "#c0392b",
}


def marka_ad(b): return MARKA_AD.get(b, b.title())
def model_ad(brand, m):
    if brand == "bmw" and m.isdigit():   return f"{m} Serisi"
    if brand == "mercedes" and len(m) <= 3: return f"{m.upper()}-Serisi"
    return m.upper() if len(m) <= 3 else m.title()
def tl(x): return f"{round(x / 5_000) * 5_000:,.0f} TL".replace(",", ".")


def metric_row(cards):
    parts = []
    for c in cards:
        dc   = c.get("delta_color", "normal")
        dval = str(c.get("delta", ""))
        delta_html = ""
        if c.get("delta"):
            if dc == "off":
                col = "#94a3b8"
            elif dc == "inverse":
                col = "#ef4444" if not dval.startswith("-") else "#22c55e"
            else:
                col = "#22c55e" if not dval.startswith("-") else "#ef4444"
            delta_html = f'<div class="mc-delta" style="color:{col}">{dval}</div>'
        tip_html = (f'<div class="mc-tip">{c["tooltip"]}</div>'
                    if c.get("tooltip") else "")
        parts.append(
            f'<div class="mc-card">'
            f'<div class="mc-label">{c["label"]}</div>'
            f'<div class="mc-val">{c["value"]}</div>'
            f'{delta_html}{tip_html}</div>'
        )
    st.markdown(f'<div class="mc-row">{"".join(parts)}</div>', unsafe_allow_html=True)


# ── model yükleme ────────────────────────────────────────────────────────────
@st.cache_resource
def yukle_model():
    eksik = [f for f in ["lgbm_model.txt", "lgbm_meta.json", "katalog.csv"]
             if not (MODELS / f).exists()]
    if eksik:
        return None, None, None, eksik
    lgbm   = lgb.Booster(model_file=str(MODELS / "lgbm_model.txt"))
    meta   = json.loads((MODELS / "lgbm_meta.json").read_text())
    katalog = pd.read_csv(MODELS / "katalog.csv", dtype={"model": str})
    return lgbm, meta, katalog, []


@st.cache_data(show_spinner="Fırsatlar hesaplanıyor…")
def hesapla_firsatlar(df):
    grup = df.groupby(["brand", "model", "year"])["price"].agg(
        grup_median="median", grup_ilan="count"
    ).reset_index()
    merged = df.merge(grup, on=["brand", "model", "year"])
    merged = merged[merged["grup_ilan"] >= 15]
    merged["indirim_pct"] = (merged["grup_median"] - merged["price"]) / merged["grup_median"] * 100
    # Cap at 60% — higher discounts are almost always scam/data-entry errors
    return merged[(merged["indirim_pct"] >= 15) & (merged["indirim_pct"] <= 60)].copy()


@st.cache_data(show_spinner="Veri yükleniyor…")
def yukle_veri():
    if not DATA.exists():
        return None
    df = pd.read_csv(DATA, dtype={"model": str, "variant": str}, encoding="utf-8")
    df["yas"] = REFERANS_YILI - df["year"]
    # Sentetik ekspertiz: ilan sırasıyla eşlenir (her ilana bir kez, filtrelemeden önce).
    eks = pd.read_csv(EKSPERTIZ)
    if len(eks) != len(df):
        raise ValueError(f"Ekspertiz satır sayısı ({len(eks)}) veriyle ({len(df)}) uyuşmuyor; "
                         "python src/hasar.py ile yeniden üretin.")
    df = pd.concat([df, eks], axis=1)
    df["kasa"] = kasa_sutunu(df)              # model + paket adından (src/kasa.py)
    df["dort_ceker"] = dort_ceker_sutunu(df)
    return df


def tahmin_et(lgbm, meta, satir):
    X          = lgbm_girdisi(satir, meta["kategoriler"], meta["ozellikler"])
    log_fiyat  = float(lgbm.predict(X)[0])
    katki      = lgbm.predict(X, pred_contrib=True)[0]
    return log_fiyat, pd.Series(katki[:-1], index=meta["ozellikler"]), float(katki[-1])


def _op_favicon():
    img = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.ellipse([2, 8, 30, 36], outline="#38bdf8", width=4)   # O ring
    d.line([(37, 8), (37, 38)], fill="white", width=4)       # P stem
    d.arc([37, 8, 53, 24], start=270, end=90, fill="white", width=4)  # P bump
    pts = [(2, 50), (10, 50), (16, 45), (22, 50), (32, 44), (44, 38), (56, 32)]
    d.line(pts, fill="#38bdf8", width=2)                     # trend line
    d.line([(52, 29), (56, 32), (52, 35)], fill="#38bdf8", width=2)   # arrow
    return img


# ── sayfa yapılandırması ─────────────────────────────────────────────────────
st.set_page_config(
    page_title="OtoPuls — Türkiye İkinci El Araç Piyasa Analizi",
    page_icon=_op_favicon(),
    layout="centered",
    menu_items={
        "Get help":          None,
        "Report a bug":      None,
        "About":             "OtoPuls · 250 bin+ ilan · LightGBM (R²=0.97) · Aralık 2025 verisi",
    },
)

# ── Global CSS (st.html avoids markdown parser interfering with CSS syntax) ───
st.html("""<style>
  #MainMenu, footer, header { visibility: hidden; }
  .stDeployButton { display: none; }
  div[data-testid="stToolbar"] { display: none; }
  .araçmetrik-hero {
    background: linear-gradient(135deg, #0f172a 0%, #1e3a5f 100%);
    border-radius: 12px;
    padding: 2rem 2.4rem 1.6rem;
    margin-bottom: 1.4rem;
    color: #fff;
  }
  .araçmetrik-hero h1 { font-size: 2rem; font-weight: 800; margin: 0 0 .3rem; letter-spacing: -.5px; display:flex; align-items:center; gap:14px; }
  .araçmetrik-hero p  { font-size: .92rem; color: #94a3b8; margin: 0; line-height: 1.5; }
  .araçmetrik-hero .badges { margin-top: 1rem; display: flex; gap: .5rem; flex-wrap: wrap; }
  .araçmetrik-hero .badge {
    background: rgba(255,255,255,.08);
    border: 1px solid rgba(255,255,255,.15);
    border-radius: 20px; padding: .18rem .7rem;
    font-size: .78rem; color: #cbd5e1;
  }
  div[data-testid="metric-container"] {
    background: rgba(255,255,255,.06); border: 1px solid rgba(255,255,255,.12);
    border-radius: 10px; padding: .8rem 1rem;
  }
  .araçmetrik-footer {
    margin-top: 2.5rem; padding-top: 1rem;
    border-top: 1px solid rgba(255,255,255,.12);
    font-size: .78rem; color: #94a3b8;
    text-align: center; line-height: 1.7;
  }
  .firsat-etiket {
    text-align: center; padding: 14px 0 6px;
    font-size: 1.9rem; font-weight: 700;
    border-radius: 10px;
    background: rgba(255,255,255,.04);
    margin-bottom: .5rem;
  }
  .mc-row { display: flex; gap: .75rem; flex-wrap: wrap; margin: .4rem 0 1rem; }
  .mc-card {
    position: relative; flex: 1; min-width: 110px;
    background: rgba(255,255,255,.06);
    border: 1px solid rgba(255,255,255,.12);
    border-radius: 10px; padding: .85rem 1rem;
    cursor: default; transition: border-color .2s, background .15s;
  }
  .mc-card:hover { border-color: rgba(56,189,248,.5); background: rgba(56,189,248,.07); }
  .mc-label { font-size: .78rem; color: #94a3b8; margin-bottom: .3rem; }
  .mc-val   { font-size: 1.55rem; font-weight: 700; color: #f1f5f9; line-height: 1.1; }
  .mc-delta { font-size: .8rem; margin-top: .28rem; line-height: 1.3; }
  .mc-tip {
    display: none; position: absolute;
    bottom: calc(100% + 8px); left: 50%; transform: translateX(-50%);
    background: #162032; border: 1px solid rgba(56,189,248,.3);
    border-radius: 8px; padding: .55rem .9rem;
    font-size: .78rem; color: #cbd5e1; line-height: 1.55;
    white-space: normal; min-width: 200px; max-width: 300px;
    z-index: 999; box-shadow: 0 6px 24px rgba(0,0,0,.55);
    pointer-events: none; text-align: left;
  }
  .mc-card:hover .mc-tip { display: block; }

  /* ── Karar sekmesi: adım kartları ve öneri kartı ────────────────────── */
  .adim-row { scroll-margin-top: 1rem; display: grid; grid-template-columns: repeat(4, 1fr); gap: .6rem; margin: .6rem 0 .4rem; }
  @media (max-width: 640px) { .adim-row { grid-template-columns: repeat(2, 1fr); } }
  .adim {
    background: rgba(255,255,255,.05); border: 1px solid rgba(255,255,255,.12);
    border-radius: 10px; padding: .55rem .7rem;
    display: flex; align-items: center; gap: .55rem;
  }
  .adim-no {
    display: inline-flex; align-items: center; justify-content: center;
    width: 1.5rem; height: 1.5rem; border-radius: 50%; flex-shrink: 0;
    background: #38bdf8; color: #0f172a; font-weight: 700; font-size: .8rem;
  }
  .adim-baslik { font-weight: 700; color: #f1f5f9; font-size: .84rem; line-height: 1.2; }
  .adim-metin  { font-size: .78rem; color: #94a3b8; line-height: 1.45; }
  .adim-yontem { font-size: .7rem; color: #38bdf8; margin-top: .15rem; font-weight: 600; letter-spacing: .03em; }
  .adim.aktif  { border-color: #38bdf8; background: rgba(56,189,248,.10); }
  .adim.sirada { opacity: .5; }
  .adim.bitti .adim-no { background: #22c55e; }
  .oneri-kart {
    background: linear-gradient(135deg, rgba(34,197,94,.14), rgba(56,189,248,.08));
    border: 1px solid rgba(34,197,94,.45); border-radius: 12px;
    padding: 1rem 1.2rem; margin: .5rem 0 .2rem;
  }
  .oneri-etiket { font-size: .78rem; color: #86efac; font-weight: 600; letter-spacing: .04em; text-transform: uppercase; }
  .oneri-ad     { font-size: 1.5rem; font-weight: 800; color: #f1f5f9; line-height: 1.2; margin-top: .2rem; }
  .oneri-alt    { font-size: .85rem; color: #94a3b8; margin-top: .25rem; }

  /* ── Tab bar ────────────────────────────────────────────────────────── */
  .stTabs [data-baseweb="tab-list"] {
    border-bottom: 1px solid rgba(255,255,255,.09) !important;
    background: transparent !important; gap: 2px !important;
  }
  .stTabs [data-baseweb="tab"] {
    color: #64748b !important; font-weight: 500 !important;
    font-size: .87rem !important; padding: .42rem .85rem !important;
    border-radius: 6px 6px 0 0 !important;
    transition: color .15s, background .15s !important;
  }
  .stTabs [data-baseweb="tab"]:hover {
    color: #cbd5e1 !important; background: rgba(255,255,255,.05) !important;
  }
  .stTabs [aria-selected="true"] {
    color: #38bdf8 !important; background: rgba(56,189,248,.07) !important;
  }
  .stTabs [data-baseweb="tab-highlight"] {
    background-color: #38bdf8 !important; height: 2px !important;
  }
  .stTabs [data-baseweb="tab-border"] { display: none !important; }

  /* ── Input / Select ─────────────────────────────────────────────────── */
  div[data-baseweb="select"] > div {
    background: rgba(15,23,42,.65) !important;
    border-color: rgba(255,255,255,.13) !important;
    border-radius: 8px !important; transition: border-color .15s !important;
  }
  div[data-baseweb="select"] > div:hover,
  div[data-baseweb="select"] > div:focus-within {
    border-color: rgba(56,189,248,.45) !important;
  }
  div[data-baseweb="input"] {
    background: rgba(15,23,42,.65) !important;
    border-color: rgba(255,255,255,.13) !important;
    border-radius: 8px !important; transition: border-color .15s !important;
  }
  div[data-baseweb="input"]:hover,
  div[data-baseweb="input"]:focus-within {
    border-color: rgba(56,189,248,.45) !important;
  }
  /* Number input ± buttons */
  button[data-testid="stNumberInputStepDown"],
  button[data-testid="stNumberInputStepUp"] {
    background: rgba(255,255,255,.04) !important;
    border-color: rgba(255,255,255,.09) !important;
    color: #64748b !important; transition: all .15s !important;
  }
  button[data-testid="stNumberInputStepDown"]:hover,
  button[data-testid="stNumberInputStepUp"]:hover {
    background: rgba(56,189,248,.14) !important;
    color: #38bdf8 !important; border-color: rgba(56,189,248,.35) !important;
  }
  /* Dropdown menu */
  [data-baseweb="menu"] {
    background: #1a2744 !important; border-radius: 8px !important;
    border: 1px solid rgba(255,255,255,.12) !important;
  }
  [data-baseweb="option"]:hover { background: rgba(56,189,248,.12) !important; }

  /* ── Form labels ────────────────────────────────────────────────────── */
  [data-testid="stWidgetLabel"] p {
    font-size: .78rem !important; color: #64748b !important;
    font-weight: 500 !important; letter-spacing: .04em !important;
    text-transform: uppercase !important;
  }

  /* ── Section headers ────────────────────────────────────────────────── */
  [data-testid="stHeading"] > h2,
  [data-testid="stHeading"] > h3 {
    border-left: 3px solid #38bdf8 !important;
    padding-left: 10px !important;
    color: #e2e8f0 !important;
    letter-spacing: -.3px !important;
  }

  /* ── Divider ────────────────────────────────────────────────────────── */
  hr { border-color: rgba(255,255,255,.09) !important; }

  /* ── Alert / Info / Warning ─────────────────────────────────────────── */
  [data-testid="stAlert"] {
    background: rgba(56,189,248,.05) !important;
    border: 1px solid rgba(56,189,248,.18) !important;
    border-radius: 9px !important;
  }
  [data-testid="stAlert"] p { color: #94a3b8 !important; }

  /* ── Slider ─────────────────────────────────────────────────────────── */
  [data-testid="stSlider"] [role="slider"] {
    background: #38bdf8 !important; border-color: #38bdf8 !important;
  }

  /* ── DataFrame ──────────────────────────────────────────────────────── */
  [data-testid="stDataFrame"] > div {
    border: 1px solid rgba(255,255,255,.1) !important;
    border-radius: 10px !important; overflow: hidden !important;
  }

  /* ── Caption ────────────────────────────────────────────────────────── */
  [data-testid="stCaptionContainer"] p { color: #94a3b8 !important; }

  /* ── Expander ───────────────────────────────────────────────────────── */
  [data-testid="stExpander"] {
    border: 1px solid rgba(255,255,255,.1) !important; border-radius: 9px !important;
  }
  [data-testid="stExpander"] summary { color: #94a3b8 !important; font-size: .85rem !important; }
</style>""")

# ── Hero banner ───────────────────────────────────────────────────────────────
st.markdown("""
<div class="araçmetrik-hero">
  <h1>
    <svg width="54" height="38" viewBox="0 0 54 38" fill="none" xmlns="http://www.w3.org/2000/svg" style="flex-shrink:0">
      <!-- O: circle ring -->
      <circle cx="13" cy="15" r="11" stroke="#38bdf8" stroke-width="2.8"/>
      <!-- P: stem + bump (geometric paths, no font dependency) -->
      <path d="M27 4 L27 26" stroke="white" stroke-width="2.8" stroke-linecap="round"/>
      <path d="M27 4 A8 8 0 0 1 27 20" stroke="white" stroke-width="2.8" stroke-linecap="round" fill="none"/>
      <!-- Trend line with arrow -->
      <path d="M2 33 L13 33 L19 28 L25 33 L35 26 L47 20" stroke="#38bdf8" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/>
      <path d="M44 17 L47 20 L44 23" stroke="#38bdf8" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/>
    </svg>
    OtoPuls
  </h1>
  <p>Türkiye ikinci el otomobil piyasasını yapay zeka ile analiz et, hangi ilanı alacağına karar ver.<br>
     Karar desteği (AHP + TOPSIS) · Fiyat tahmini · Piyasa analizi</p>
  <div class="badges">
    <span class="badge">250.955 ilan</span>
    <span class="badge">R² = 0.97</span>
    <span class="badge">Ortanca hata %5.9</span>
    <span class="badge">LightGBM</span>
    <span class="badge">Aralık 2025</span>
  </div>
</div>
""", unsafe_allow_html=True)

lgbm_model, meta, katalog, eksik_dosyalar = yukle_model()
veri = yukle_veri()

# Üstte iki bölüm: karar desteği ve piyasa analizleri (altı analiz sekmesi ikincinin içinde).
tab0, ust_analiz = st.tabs(["🎯 Hangi İlanı Almalıyım?", "📊 Piyasa Analizleri"])
ANALIZ_ADLARI = ["🔍 Fiyat Tahmini", "📉 Değer Kaybı", "💡 Fırsat Dedektörü",
                 "📊 Genel Bakış", "🏆 En İyi Fırsatlar", "🔄 Karşılaştırma"]
# Sade görünüm: yalnızca karar desteğini açıklayan iki analiz gösterilir (fiyat modeli ve veri).
# Diğer dört sekmenin kodu duruyor; hepsini göstermek için TUM_ANALIZLER = True yapın.
TUM_ANALIZLER = False
GOSTERILEN_ANALIZLER = ANALIZ_ADLARI if TUM_ANALIZLER else ["🔍 Fiyat Tahmini", "📊 Genel Bakış"]
with ust_analiz:
    _sekmeler = dict(zip(GOSTERILEN_ANALIZLER, st.tabs(GOSTERILEN_ANALIZLER)))
tab1, tab2, tab3, tab4, tab5, tab6 = (_sekmeler.get(ad) for ad in ANALIZ_ADLARI)


# ════════════════════════════════════════════════════════════════════════════
#  TAB 0 — Hangi İlanı Almalıyım? (AHP + TOPSIS)
# ════════════════════════════════════════════════════════════════════════════
# Sade görünüm: karar sihirbazında yalnızca hazır öncelik profilleri, öneri ve tek cümlelik sağlamlık
# sonucu görünür. İkili karşılaştırmalar, ağırlık yüzdeleri, duyarlılık tablosu ve yöntem adımları
# gizlenir (hesap aynıdır). Hepsini göstermek için uygulamayı OTOPULS_TAM=1 ortam değişkeniyle başlatın.
SADE_KARAR = os.environ.get("OTOPULS_TAM", "0") != "1"

ADIMLAR = [
    (1, "Kısıtlarını gir", "Bütçe, model yılı, km, marka ve yakıt. Uymayan ilanlar elenir.", "FİLTRE"),
    (2, "Önceliklerini söyle", "Ölçütleri ikişer ikişer karşılaştır. Hangisi senin için daha önemli?", "AHP"),
    (3, "Öneriyi gör", "Kalan ilanlar ideal ilana yakınlığına göre sıralanır, en iyisi önerilir.", "TOPSIS"),
    (4, "Sağlamlığı kontrol et", "Önceliklerin biraz değişse öneri değişir mi?", "DUYARLILIK ANALİZİ"),
]


@st.cache_data(show_spinner="Adaylar değerlendiriliyor…", max_entries=32)
def karar_adaylari(_veri, _lgbm, _kategoriler, _ozellikler,
                   butce, markalar, yil_min, yil_max, km_max, yakitlar, modeller=(), kasalar=(),
                   dort_ceker=False):
    """(adaylar, filtreye uyan toplam ilan sayısı); adaylar modelin piyasa değeri tahminini (tahmin, TL) içerir."""
    ad, n_toplam = adaylari_filtrele_sayili(_veri, butce, list(markalar), yil_min, yil_max,
                                            km_max, list(yakitlar), modeller=list(modeller),
                                            kasalar=list(kasalar), dort_ceker=dort_ceker)
    if ad.empty:
        return ad, n_toplam
    ad = model_ozellikleri(ad)
    ad["tahmin"] = np.exp(_lgbm.predict(lgbm_girdisi(ad, _kategoriler, _ozellikler)))
    return ad, n_toplam


def _tl_tam(x): return f"{x:,.0f} TL".replace(",", ".")
def _binlik(x): return f"{int(x):,}".replace(",", ".")


SAATY = [9, 8, 7, 6, 5, 4, 3, 2]
CIFTLER = [(i, j) for i in range(len(KRITERLER)) for j in range(i + 1, len(KRITERLER))]
ILERI_ETIKET = {1: "Önceliklere geç →", 2: "Öneriyi göster →", 3: "Sağlamlığı kontrol et →"}
UYARI_BOS = "Bu kriterlere uyan ilan bulunamadı. Bütçeyi ya da filtreleri genişletin."


def ahp_secenekleri(i, j):
    """Bir ölçüt çiftinin kaydırıcı seçenekleri: [(etiket, Saaty değeri)]."""
    A_ad, B_ad = KRITERLER[i], KRITERLER[j]
    return ([(f"{v} kat {A_ad} önemli", float(v)) for v in SAATY]
            + [("Eşit", 1.0)]
            + [(f"{v} kat {B_ad} önemli", 1.0 / v) for v in reversed(SAATY)])


KENDIM = "Kendim ayarlayacağım"
# Hazır öncelik profilleri: her biri 10 ikili karşılaştırmayı doldurur (çift -> kaydırıcı etiketi).
# Belirtilmeyen çiftler "Eşit" kalır. Ağırlıklar bu cevaplardan AHP ile hesaplanır.
PROFILLER = {
    "Dengeli": ("Beş ölçüt eşit önemde.", {}),
    "En ucuzu olsun": ("Fiyat öne çıkar.", {
        (0, 1): "5 kat Fiyat önemli", (0, 2): "5 kat Fiyat önemli", (0, 3): "3 kat Fiyat önemli",
        (1, 3): "2 kat Adil fiyat farkı önemli", (2, 3): "2 kat Adil fiyat farkı önemli",
        (0, 4): "3 kat Fiyat önemli", (1, 4): "2 kat Hasar önemli", (2, 4): "2 kat Hasar önemli"}),
    "Az kullanılmış olsun": ("Km ve yaş öne çıkar.", {
        (0, 1): "4 kat Km önemli", (0, 2): "2 kat Yaş önemli", (1, 2): "2 kat Km önemli",
        (1, 3): "4 kat Km önemli", (2, 3): "2 kat Yaş önemli",
        (0, 4): "2 kat Hasar önemli", (1, 4): "2 kat Km önemli", (3, 4): "2 kat Hasar önemli"}),
    "Kelepir olsun": ("Piyasa değerinin altında olması öne çıkar.", {
        (0, 1): "2 kat Fiyat önemli", (0, 2): "2 kat Fiyat önemli",
        (0, 3): "3 kat Adil fiyat farkı önemli", (1, 3): "5 kat Adil fiyat farkı önemli",
        (2, 3): "5 kat Adil fiyat farkı önemli",
        (1, 4): "2 kat Hasar önemli", (2, 4): "2 kat Hasar önemli", (3, 4): "2 kat Adil fiyat farkı önemli"}),
}


def _profil_uygula():
    """Seçilen hazır profilin ikili karşılaştırmalarını kaydırıcılara yazar."""
    profil = st.session_state["k0_profil"]
    if profil in PROFILLER:
        cevap = PROFILLER[profil][1]
        for i, j in CIFTLER:
            st.session_state[f"k0_ahp_{i}_{j}"] = cevap.get((i, j), "Eşit")


def _elle_ayarlandi():
    st.session_state["k0_profil"] = KENDIM


def _adim_git(n):
    st.session_state["k0_adim"] = n
    st.session_state["k0_kaydir"] = True


def adim_basina_kaydir():
    """Adım değişince sayfayı adım şeridine kaydırır (düğmeler sayfanın altında olduğu için)."""
    if st.session_state.pop("k0_kaydir", False):
        components.html(
            "<script>const e = window.parent.document.querySelector('.adim-row');"
            "if (e) e.scrollIntoView({block: 'start'});</script>"
            f"<!-- {st.session_state['k0_adim']} -->", height=0)


def adim_seridi(aktif):
    """Üstteki dört adımlık şerit: geçilen adım ✓, bulunulan adım vurgulu ve açıklamalı."""
    parcalar = []
    for no, baslik, metin, yontem in ADIMLAR:
        sinif = "aktif" if no == aktif else ("bitti" if no < aktif else "sirada")
        isaret = "✓" if no < aktif else no
        parcalar.append(
            f'<div class="adim {sinif}"><span class="adim-no">{isaret}</span>'
            f'<div><div class="adim-baslik">{baslik}</div>'
            f'<div class="adim-yontem">{"" if SADE_KARAR else yontem}</div></div></div>')
    st.markdown('<div class="adim-row">' + "".join(parcalar) + "</div>", unsafe_allow_html=True)


def adim_dugmeleri(aktif):
    st.divider()
    c_geri, _, c_ileri = st.columns([1.2, 2.2, 1.8])
    if aktif > 1:
        c_geri.button("← Geri", key="k0_geri", on_click=_adim_git, args=(aktif - 1,),
                      use_container_width=True)
    if aktif < len(ADIMLAR):
        c_ileri.button(ILERI_ETIKET[aktif], key="k0_ileri", type="primary", on_click=_adim_git,
                       args=(aktif + 1,), use_container_width=True)
    else:
        c_ileri.button("Baştan başla", key="k0_bastan", on_click=_adim_git, args=(1,),
                       use_container_width=True)


@st.fragment
def karar_sihirbazi():
    """Dört adımlı karar akışı. Fragment olduğu için içindeki her etkileşim yalnızca bu bölümü
    yeniden çalıştırır; analiz sekmeleri yeniden hesaplanmaz."""
    ss = st.session_state
    y_min, y_max = int(veri["year"].min()), int(veri["year"].max())
    varsayilan = {"k0_adim": 1, "k0_butce": 1_000_000, "k0_marka": [],
                  "k0_yil": (max(y_min, y_max - 9), y_max), "k0_km": 150_000, "k0_yakit": [],
                  "k0_profil": "Dengeli", "k0_model": [], "k0_kasa": [], "k0_4x4": False}
    varsayilan.update({f"k0_ahp_{i}_{j}": "Eşit" for i, j in CIFTLER})
    for k, v in varsayilan.items():
        ss.setdefault(k, v)
        ss[k] = ss[k]  # ekranda olmayan adımın girdileri Streamlit tarafından silinmesin

    adim = min(max(int(ss["k0_adim"]), 1), len(ADIMLAR))
    st.write("Bütçeni ve önceliklerini söyle, sana uyan ilanı önerelim.")
    adim_seridi(adim)
    adim_basina_kaydir()

    # Tek kapta çizilir: adım değişince önceki adımın içeriği ekranda asılı kalmaz.
    with st.empty().container():
        # ── Adım 1: kısıtlar ────────────────────────────────────────────────
        if adim == 1:
            st.markdown("##### 1 · Kısıtların")
            st.caption("Bütçene ve isteklerine uymayan ilanlar elenir.")
            c1, c2, c3 = st.columns(3)
            with c1:
                st.number_input("Bütçe (TL)", min_value=0, step=50_000, key="k0_butce")
            with c2:
                st.slider("Model yılı", y_min, y_max, key="k0_yil")
            with c3:
                st.slider("En çok km", 0, 300_000, step=5_000, key="k0_km")
            c4, c5 = st.columns(2)
            with c4:
                st.multiselect("Marka (boş = hepsi)", sorted(veri["brand"].unique(), key=marka_ad),
                               format_func=marka_ad, placeholder="Bütün markalar", key="k0_marka")
            with c5:
                # Model seçenekleri seçilen markalardan gelir; marka kaldırılınca o markanın modelleri düşer.
                markalar_secili = ss["k0_marka"] or sorted(veri["brand"].unique(), key=marka_ad)
                model_secenek = sorted(
                    {f"{b}/{m}" for b, m in veri[veri["brand"].isin(markalar_secili)][["brand", "model"]]
                     .drop_duplicates().itertuples(index=False)},
                    key=lambda k: (marka_ad(k.split("/", 1)[0]), model_ad(*k.split("/", 1))))
                ss["k0_model"] = [k for k in ss["k0_model"] if k in model_secenek]
                st.multiselect("Model (boş = markanın bütün modelleri)", model_secenek,
                               format_func=lambda k: f"{marka_ad(k.split('/', 1)[0])} {model_ad(*k.split('/', 1))}",
                               placeholder="Bütün modeller", key="k0_model")
            c6, c7, c8 = st.columns([1.2, 1.2, 0.8], vertical_alignment="bottom")
            with c6:
                st.multiselect("Kasa tipi (boş = hepsi)", KASALAR, placeholder="Bütün kasalar", key="k0_kasa")
            with c7:
                st.multiselect("Yakıt (boş = hepsi)", sorted(veri["yakit_tipi"].unique()),
                               placeholder="Bütün yakıt tipleri", key="k0_yakit")
            with c8:
                st.checkbox("Yalnız dört çeker (4x4)", key="k0_4x4",
                            help="Paket adında xDrive, quattro, 4Matic, 4Motion geçen ilanlar.")
            st.caption("Kasa tipi ilanda yazmıyorsa modelin en yaygın kasası varsayılır (örneğin Egea sedan). "
                       "Veri setinde SUV ve arazi aracı yok; dört çeker yalnız paket adından anlaşılır.")

        butce = int(ss["k0_butce"])
        k0_markalar, k0_yakit = tuple(ss["k0_marka"]), tuple(ss["k0_yakit"])
        k0_yil, k0_km = tuple(ss["k0_yil"]), int(ss["k0_km"])
        k0_model, k0_kasa, k0_4x4 = tuple(ss["k0_model"]), tuple(ss["k0_kasa"]), bool(ss["k0_4x4"])

        if adim == 1:
            _, n_uyan = adaylari_filtrele_sayili(veri, butce, list(k0_markalar), k0_yil[0], k0_yil[1],
                                                 k0_km, list(k0_yakit), modeller=list(k0_model),
                                                 kasalar=list(k0_kasa), dort_ceker=k0_4x4)
            if n_uyan == 0:
                st.warning(UYARI_BOS)
            else:
                st.info(f"Bu kısıtlara uyan {_binlik(n_uyan)} ilan var.")

        # ── Adım 2: AHP ─────────────────────────────────────────────────────
        if adim == 2:
            st.markdown("##### 2 · Önceliklerin")
            if SADE_KARAR and ss["k0_profil"] not in PROFILLER:
                ss["k0_profil"] = "Dengeli"
                _profil_uygula()
            st.radio("Senin için ne önemli?", list(PROFILLER) + ([] if SADE_KARAR else [KENDIM]),
                     key="k0_profil",
                     captions=[v[0] for v in PROFILLER.values()]
                              + ([] if SADE_KARAR else [f"{len(CIFTLER)} karşılaştırmayı elle yap."]),
                     on_change=_profil_uygula)
            with st.expander("Ölçütler ne anlama geliyor?"):
                st.markdown(
                    "İlanlar beş ölçüte göre karşılaştırılır:\n"
                    "- **Fiyat**: ilan fiyatı. Düşük olan iyidir.\n"
                    "- **Km**: aracın kilometresi. Düşük olan iyidir.\n"
                    "- **Yaş**: aracın yaşı. Düşük olan iyidir.\n"
                    "- **Adil fiyat farkı**: ilan, modelin tahmin ettiği piyasa değerinin yüzde kaç altında. "
                    "Yüksek olan iyidir. Örnek: piyasa değeri 1.000.000 TL, ilan 900.000 TL ise fark %10.\n"
                    "- **Hasar**: ekspertizdeki değişen ve boyalı parçalar ile tramer kaydı. Düşük olan iyidir. "
                    "Kaput (en ağır), tavan, şase ve direk ağır sayılır; plastik tamponun değişmesi puan "
                    "düşürmez. Tramer tutarı kaza yılından bugünün parasına enflasyonla çevrilir. "
                    "*Ekspertiz bilgileri sentetiktir: ders projesi için kurallı olarak üretildi.*")
        if adim == 2 and not SADE_KARAR:
            with st.expander("İkili karşılaştırmalar (AHP)", expanded=ss["k0_profil"] == KENDIM):
                st.caption(f"Seçtiğin profil bu {len(CIFTLER)} karşılaştırmayı doldurdu; istersen elle değiştir. "
                           "Kaydırıcıyı daha önemli bulduğun ölçüte doğru çek: ortası \"Eşit\", "
                           "uçlar \"9 kat önemli\".")
                for n, (i, j) in enumerate(CIFTLER, start=1):
                    A_ad, B_ad = KRITERLER[i], KRITERLER[j]
                    c_no, c_sol, c_kay, c_sag = st.columns([0.5, 1.6, 5, 1.6], vertical_alignment="bottom")
                    c_no.markdown(f"<div style='color:#94a3b8;padding-bottom:.6rem'>{n}/{len(CIFTLER)}</div>",
                                  unsafe_allow_html=True)
                    c_sol.markdown(f"<div style='text-align:right;font-weight:600;padding-bottom:.6rem'>"
                                   f"{A_ad}</div>", unsafe_allow_html=True)
                    with c_kay:
                        st.select_slider(f"{A_ad} ↔ {B_ad}", options=[s[0] for s in ahp_secenekleri(i, j)],
                                         key=f"k0_ahp_{i}_{j}", label_visibility="collapsed",
                                         on_change=_elle_ayarlandi)
                    c_sag.markdown(f"<div style='font-weight:600;padding-bottom:.6rem'>{B_ad}</div>",
                                   unsafe_allow_html=True)

        cevaplar = {(i, j): dict(ahp_secenekleri(i, j))[ss[f"k0_ahp_{i}_{j}"]] for i, j in CIFTLER}
        A = ahp_matris(cevaplar)
        ahp = ahp_agirliklar(A)
        w = ahp["agirlik"]

        if adim == 2 and not SADE_KARAR:
            st.markdown("**Bu cevaplardan çıkan ağırlıklar**")
            g1, g2 = st.columns([3, 2])
            with g1:
                w_df = pd.DataFrame({"Kriter": KRITERLER, "Ağırlık": w})
                w_taban = alt.Chart(w_df).encode(
                    x=alt.X("Ağırlık:Q", axis=alt.Axis(format=".0%"), scale=alt.Scale(domain=[0, 1.1])),
                    y=alt.Y("Kriter:N", sort=KRITERLER, title=""),
                    tooltip=["Kriter:N", alt.Tooltip("Ağırlık:Q", format=".1%")],
                )
                w_chart = (
                    w_taban.mark_bar(cornerRadiusTopRight=4, cornerRadiusBottomRight=4, color="#38bdf8")
                    + w_taban.mark_text(align="left", dx=4, color="#94a3b8")
                             .encode(text=alt.Text("Ağırlık:Q", format=".0%"))
                ).properties(height=170)
                st.altair_chart(w_chart, use_container_width=True)
            with g2:
                if ahp["cr"] > 0.10:
                    st.warning(f"Karşılaştırmalar tutarsız (CR = {ahp['cr']:.3f}). Bazı tercihleri gözden geçirin.")
                else:
                    st.success(f"Karşılaştırmalar tutarlı (CR = {ahp['cr']:.3f} ≤ 0.10).")

        # ── Adım 3 ve 4: TOPSIS ve duyarlılık ───────────────────────────────
        if adim >= 3:
            adaylar, n_toplam = karar_adaylari(veri, lgbm_model, meta["kategoriler"], meta["ozellikler"],
                                               butce, k0_markalar, k0_yil[0], k0_yil[1], k0_km, k0_yakit,
                                               k0_model, k0_kasa, k0_4x4)
            kdf, X = (None, None) if adaylar.empty else karar_matrisi(adaylar)
            if adaylar.empty:
                st.warning(UYARI_BOS)
            elif len(kdf) == 0:
                st.warning(f"Filtreye uyan {_binlik(len(adaylar))} ilanın hepsi, fiyatı tahmini piyasa "
                           f"değerinin %{SUPHELI_ESIK * 100:.0f} veya daha fazla altında olduğu için şüpheli "
                           "sayılıp elendi. Bütçeyi ya da filtreleri genişletin.")
            else:
                t = topsis(X, w, YONLER)
                kdf["skor"] = t["skor"]
                sira = np.argsort(-t["skor"], kind="stable")
                ilk = sira[:10]
                en = kdf.iloc[ilk[0]]

                def arac_adi(r):
                    return (f"{marka_ad(r['brand'])} {model_ad(r['brand'], r['model'])} "
                            f"{r['variant']}")

                if adim == 3:
                    st.markdown(f"##### 3 · Önerilen ilan  <small>({len(kdf):,} aday içinden)</small>"
                                .replace(",", "."), unsafe_allow_html=True)
                    if len(kdf) < 5:
                        st.warning(f"Yalnızca {len(kdf)} aday ilan bulundu; karşılaştırma sınırlı olabilir. "
                                   "Filtreleri genişletmeyi düşünün.")
                    if ahp["cr"] > 0.10:
                        st.warning(f"Öncelik cevapların tutarsız (CR = {ahp['cr']:.3f}); sonuç güvenilir "
                                   "olmayabilir. 2. adıma dönüp gözden geçir.")
                    if not SADE_KARAR:
                        st.caption("Ağırlıkların: " + " · ".join(
                            f"{ad} %{w[k] * 100:.0f}" for k, ad in enumerate(KRITERLER)))
                    st.markdown(
                        '<div class="oneri-kart"><div class="oneri-etiket">Önceliklerine en uygun ilan</div>'
                        f'<div class="oneri-ad">{arac_adi(en)} ({int(en["year"])})</div>'
                        f'<div class="oneri-alt">{_binlik(en["km"])} km · {en["city"]}</div></div>',
                        unsafe_allow_html=True)
                    metric_row([
                        {"label": "İlan fiyatı", "value": _tl_tam(en["price"])},
                        {"label": "Tahmini piyasa değeri", "value": tl(en["tahmin"]),
                         "delta": f"{en['adil_fark'] * 100:+.0f}% adil fark"
                                  + (" · ⚠ kontrol et" if en["adil_fark"] > ADIL_FARK_DOYUM else ""),
                         "delta_color": "off"},
                        ({"label": "Uygunluk puanı", "value": f"{en['skor'] * 100:.0f} / 100",
                          "tooltip": "100'e yaklaştıkça önceliklerine daha uygun"} if SADE_KARAR else
                         {"label": "TOPSIS skoru", "value": f"{en['skor']:.3f}",
                          "tooltip": "1'e yaklaştıkça ideal ilana yakın"}),
                    ])

                    # Neden bu ilan? — her kriterde ilanın adaylar arasındaki yeri
                    X_gercek = X.copy()
                    X_gercek[:, ADIL] = kdf["adil_fark"].to_numpy()  # açıklamada doyumsuz gerçek değer

                    def deger_metni(r, ad):
                        af = r["adil_fark"] * 100
                        return {
                            "Fiyat": _tl_tam(r["price"]),
                            "Km": f"{_binlik(r['km'])} km",
                            "Yaş": f"{int(r['yas'])} yaşında" if int(r["yas"]) > 0 else "bu yılın modeli",
                            "Adil fiyat farkı": f"piyasa değerinin %{abs(af):.0f} {'altında' if af >= 0 else 'üstünde'}",
                            "Hasar": ekspertiz_kisa(r),
                        }[ad]

                    KIYAS = {"Fiyat": "daha ucuz", "Km": "daha az km'li", "Yaş": "daha yeni",
                             "Adil fiyat farkı": "daha avantajlı", "Hasar": "daha az hasarlı"}

                    def neden_satirlari(r, idx):
                        konum = aday_konumu(X_gercek, idx, YONLER)
                        satirlar = []
                        for k in np.argsort(-w, kind="stable"):
                            ad = KRITERLER[k]
                            agirlik_notu = "" if SADE_KARAR else f" (ağırlık %{w[k] * 100:.0f})"
                            if ad == "Hasar" and r["hasar"] == 0:  # eşitlik çok: "daha az" yanıltır
                                satirlar.append(f"- **{ad}**{agirlik_notu}: hasarsız · adayların "
                                                f"%{konum[k] * 100:.0f} kadarında boya, değişen ya da tramer var")
                                continue
                            satirlar.append(f"- **{ad}**{agirlik_notu}: {deger_metni(r, ad)} · "
                                            f"adayların %{konum[k] * 100:.0f} kadarından {KIYAS[ad]}")
                        return satirlar

                    def puan_metni(r):
                        return (f"Uygunluk puanı {r['skor'] * 100:.0f} / 100" if SADE_KARAR
                                else f"TOPSIS skoru {r['skor']:.3f}")

                    st.markdown("**Neden bu ilan?** Önceliklerine göre (en önemliden başlayarak):\n"
                                + "\n".join(neden_satirlari(en, ilk[0])))
                    st.markdown(f"**Ekspertiz** <small>(sentetik)</small>: {ekspertiz_ozeti(en)}",
                                unsafe_allow_html=True)

                    if len(ilk) > 1:
                        st.markdown("**Sıralamadaki diğer ilanlar** · nedenini görmek için ilana tıkla")
                    for sira_no, idx in enumerate(ilk[1:], start=2):
                        r = kdf.iloc[idx]
                        baslik = (f"{sira_no}. {arac_adi(r)} ({int(r['year'])}) · {_tl_tam(r['price'])} · "
                                  f"{_binlik(r['km'])} km · {ekspertiz_kisa(r)}")
                        with st.expander(baslik):
                            fark = birinciyle_fark(t, idx, ilk[0])
                            geride = [k for k in np.argsort(-fark, kind="stable") if fark[k] > 1e-12][:2]
                            onde = [k for k in np.argsort(fark, kind="stable") if fark[k] < -1e-12][:2]
                            if geride:
                                st.markdown("**Neden 1. değil?** Birinci ilandan en çok şurada geride kalıyor: "
                                            + "; ".join(f"**{KRITERLER[k]}** ({deger_metni(r, KRITERLER[k])}, "
                                                        f"1. ilanda {deger_metni(en, KRITERLER[k])})"
                                                        for k in geride) + ".")
                            if onde:
                                st.markdown("Buna karşılık birinciden iyi olduğu yer: "
                                            + "; ".join(f"**{KRITERLER[k]}** ({deger_metni(r, KRITERLER[k])})"
                                                        for k in onde) + ".")
                            st.markdown(f"**Neden {sira_no}. sırada?** {puan_metni(r)}. "
                                        "Önceliklerine göre:\n" + "\n".join(neden_satirlari(r, idx)))
                            st.markdown(f"**Ekspertiz** <small>(sentetik)</small>: {ekspertiz_ozeti(r)}",
                                        unsafe_allow_html=True)

                    top = kdf.iloc[ilk].copy()
                    top["Araç"] = [arac_adi(r) for _, r in top.iterrows()]
                    with st.expander(f"Tablo olarak: ilk {len(top)} ilan"):
                        tablo = pd.DataFrame({
                            "Araç": top["Araç"], "Yıl": top["year"].astype(int), "Km": top["km"].astype(int),
                            "Şehir": top["city"], "Fiyat": top["price"].map(_tl_tam),
                            "Piyasa değeri": top["tahmin"].map(tl),
                            "Adil fark %": (top["adil_fark"] * 100).round(1),
                            "Ekspertiz (sentetik)": [ekspertiz_kisa(r) for _, r in top.iterrows()],
                            "Hasar puanı": top["hasar"].round(2), "Skor": top["skor"].round(3),
                            "Not": np.where(top["adil_fark"] > ADIL_FARK_DOYUM, "⚠ kontrol et", ""),
                        })
                        tablo.index = range(1, len(tablo) + 1)
                        st.dataframe(tablo, use_container_width=True)
                        st.caption(f"Piyasa değerinin altında olmak en fazla %{ADIL_FARK_DOYUM * 100:.0f} seviyesine "
                                   "kadar puan getirir (doyum noktası); bunun üstündeki ilanlar ⚠ ile işaretlenir. "
                                   "Bu ilanları satın almadan önce ayrıca kontrol edin. Hasar puanı 0 (hasarsız) "
                                   "ile 1 arasıdır.")

                    notlar = []
                    if n_toplam > N_MAX:
                        notlar.append(f"Filtreye uyan {n_toplam:,} ilan vardı; hesaplama için rastgele "
                                      f"{N_MAX:,} ilan örneklendi.".replace(",", "."))
                    elenen = len(adaylar) - len(kdf)
                    if elenen > 0:
                        notlar.append(f"{_binlik(elenen)} ilan, fiyatı tahmini piyasa değerinin çok altında "
                                      f"olduğu için elendi (eşik: %{SUPHELI_ESIK * 100:.0f}; muhtemel hatalı "
                                      "fiyat ya da dolandırıcılık).")
                    if notlar:
                        st.caption(" ".join(notlar))

                if adim == 4:
                    dy = duyarlilik(X, w, YONLER)
                    ayni = int(dy["En iyi aynı"].sum())
                    if SADE_KARAR:
                        st.markdown("##### 4 · Öneri ne kadar sağlam?")
                        st.caption(f"Önerilen ilan: {arac_adi(en)} ({int(en['year'])}). Önceliklerini biraz "
                                   f"değiştirip ilanları {len(dy)} kez yeniden sıraladık.")
                        if ayni == len(dy):
                            st.success(f"Önerilen ilan {len(dy)} denemenin hepsinde birinci kaldı. "
                                       "Fikrin biraz değişse de öneri aynı kalıyor.")
                        else:
                            degisen = (~dy["En iyi aynı"]).groupby(dy["Kriter"]).sum()
                            en_hassas = degisen[degisen == degisen.max()].index.tolist()
                            st.info(f"Önerilen ilan {len(dy)} denemenin {ayni} tanesinde birinci kaldı. "
                                    f"Sonucu en çok {' ve '.join(en_hassas)} konusundaki tercihin etkiliyor; "
                                    "bundan emin değilsen 3. adımdaki ilk birkaç ilana birlikte bak.")
                    else:
                        st.markdown("##### 4 · Sonuç ne kadar sağlam? (duyarlılık analizi)")
                        st.caption(f"Önerilen ilan: {arac_adi(en)} ({int(en['year'])}). Her kriterin ağırlığı %10 ve "
                                   "%20 artırılıp azaltıldı (diğerleri oranları korunarak yeniden dağıtıldı) ve "
                                   "TOPSIS her senaryo için yeniden çalıştırıldı.")
                    if SADE_KARAR:
                        pass
                    elif ayni == len(dy):
                        st.success(f"Önerilen ilan {len(dy)} senaryonun hepsinde birinci kaldı: "
                                   "karar, ağırlıklardaki küçük değişikliklere karşı sağlam.")
                    else:
                        degisen = (~dy["En iyi aynı"]).groupby(dy["Kriter"]).sum()
                        degisen = degisen[degisen > 0].sort_values(ascending=False, kind="stable")
                        en_hassas = degisen[degisen == degisen.max()].index.tolist()
                        detay = ", ".join(f"{k} ({int(v)} senaryoda)" for k, v in degisen.items())
                        st.info(f"Önerilen ilan {len(dy)} senaryonun {ayni} tanesinde birinci kaldı. "
                                f"Birincinin değiştiği kriterler: {detay}. Sonuç en çok "
                                f"{' ve '.join(en_hassas)} ağırlığına duyarlı; bu tercihinden emin değilsen "
                                "ilk sıradaki birkaç ilanı birlikte değerlendir.")
                if adim == 4 and not SADE_KARAR:
                    ilk3 = min(3, len(kdf))

                    def senaryo_ad(o):
                        return f"{'+' if o > 0 else '−'}%{abs(o) * 100:.0f}"

                    dy_tablo = dy.assign(
                        Senaryo=[senaryo_ad(o) for o in dy["Değişim"]],
                        Sonuç=[("✓ aynı" if a else "✗ değişti") + f" · {o}/{ilk3}"
                               for a, o in zip(dy["En iyi aynı"], dy["İlk 3 ortak"])],
                    ).pivot(index="Kriter", columns="Senaryo", values="Sonuç")
                    dy_tablo = dy_tablo.reindex(index=KRITERLER,
                                                columns=[senaryo_ad(o) for o in (-0.2, -0.1, 0.1, 0.2)])
                    st.dataframe(dy_tablo, use_container_width=True)
                    st.caption(f"Sütunlar ağırlıktaki değişimi gösterir. ✓ aynı: önerilen ilan birinci kaldı. "
                               f"✗ değişti: başka ilan birinci oldu. Kesir: ilk {ilk3} ilandan kaçı yerinde kaldı.")

                    # ── Yöntem adımları ─────────────────────────────────────
                    with st.expander("Yöntem adımları (AHP + TOPSIS hesabı)"):
                        st.markdown("**1) İkili karşılaştırma matrisi (AHP, Saaty 1/9–9)**")
                        st.dataframe(pd.DataFrame(A, index=KRITERLER, columns=KRITERLER).round(3),
                                     use_container_width=True)
                        st.markdown("**2) Kriter ağırlıkları ve tutarlılık**")
                        st.dataframe(pd.DataFrame({"Kriter": KRITERLER, "Ağırlık": w.round(4)}).set_index("Kriter").T,
                                     use_container_width=True)
                        st.write(f"λmax = {ahp['lambda_max']:.4f} · CI = {ahp['ci']:.4f} · "
                                 f"CR = {ahp['cr']:.4f} (CR ≤ 0.10 ise tutarlı)")
                        st.markdown("**3) Karar matrisi** (sıralamadaki ilk 10 ilan)")
                        ad_idx = [f"{n}. ilan" for n in range(1, len(ilk) + 1)]
                        km_df = pd.DataFrame(X[ilk], index=ad_idx, columns=KRITERLER).round(3)
                        km_df["(gerçek adil fark)"] = kdf["adil_fark"].to_numpy()[ilk].round(3)
                        st.dataframe(km_df, use_container_width=True)
                        st.caption(f"Adil fiyat farkı sütunu doyum noktası nedeniyle en fazla "
                                   f"{ADIL_FARK_DOYUM:.2f} değerini alır; TOPSIS bu kırpılmış değeri kullanır. "
                                   "Gerçek değer son sütunda gösterilmiştir (hesaba girmez).")
                        st.markdown("**4) Normalize matris (vektör normu) ve ağırlıklı normalize matris**")
                        st.caption("Normalize: r_ij = x_ij / √(Σ x_ij²) · Ağırlıklı: v_ij = w_j · r_ij")
                        st.caption(f"Kare toplamları ve karekök, tüm {_binlik(len(kdf))} aday ilan üzerinden "
                                   "alınır (aşağıdaki tablolar yalnızca ilk 10 satırı gösterir). Adil fiyat "
                                   f"farkı karar matrisinde en fazla %{ADIL_FARK_DOYUM * 100:.0f} olacak şekilde kırpılmıştır (doyum).")
                        st.dataframe(pd.DataFrame([t["norm"]], index=[f"√Σx² (tüm {_binlik(len(kdf))} aday)"],
                                                  columns=KRITERLER).round(3), use_container_width=True)
                        n1, n2 = st.columns(2)
                        with n1:
                            st.dataframe(pd.DataFrame(t["normalize"][ilk], index=ad_idx, columns=KRITERLER).round(4),
                                         use_container_width=True)
                        with n2:
                            st.dataframe(pd.DataFrame(t["agirlikli"][ilk], index=ad_idx, columns=KRITERLER).round(4),
                                         use_container_width=True)
                        st.markdown("**5) İdeal (A⁺) ve negatif ideal (A⁻) çözüm**")
                        st.caption("Maliyet kriterlerinde (Fiyat, Km, Yaş, Hasar) A⁺ = en küçük, "
                                   "fayda kriterinde (Adil fiyat farkı) A⁺ = en büyük değer.")
                        st.dataframe(pd.DataFrame([t["ideal"], t["negatif_ideal"]], index=["A⁺", "A⁻"],
                                                  columns=KRITERLER).round(4), use_container_width=True)
                        st.markdown("**6) Uzaklıklar ve yakınlık skoru**")
                        st.latex(r"d_i^{+}=\sqrt{\sum_j (v_{ij}-v_j^{+})^2},\quad "
                                 r"d_i^{-}=\sqrt{\sum_j (v_{ij}-v_j^{-})^2},\quad "
                                 r"C_i=\frac{d_i^{-}}{d_i^{+}+d_i^{-}}")
                        st.dataframe(pd.DataFrame({"d⁺": t["d_arti"][ilk], "d⁻": t["d_eksi"][ilk],
                                                   "Skor (Cᵢ)": t["skor"][ilk]}, index=ad_idx).round(4),
                                     use_container_width=True)

        adim_dugmeleri(adim)


with tab0:
    st.subheader("Hangi İlanı Almalıyım?")

    if eksik_dosyalar:
        st.warning("Model dosyaları bulunamadı: " + ", ".join(eksik_dosyalar) + ".")
    elif veri is None:
        st.warning("İşlenmiş veri bulunamadı. `python src/temizle.py` çalıştırılmalı.")
    else:
        karar_sihirbazi()


# ════════════════════════════════════════════════════════════════════════════
#  TAB 1 — Fiyat Tahmini
# ════════════════════════════════════════════════════════════════════════════
with tab1:
    if eksik_dosyalar:
        st.error("Model dosyaları bulunamadı: " + ", ".join(eksik_dosyalar)
                 + ". Önce `python src/temizle.py`, ardından `notebooks/05_modelleme.ipynb` çalıştırılmalı.")
        st.stop()

    sol, sag = st.columns(2)
    with sol:
        markalar  = sorted(katalog["brand"].unique(), key=marka_ad)
        marka     = st.selectbox("Marka", markalar, format_func=marka_ad,
                                 index=markalar.index("volkswagen") if "volkswagen" in markalar else 0,
                                 key="t1_marka")
        k_marka   = katalog[katalog["brand"] == marka]
        modeller  = sorted(k_marka["model"].unique(), key=lambda m: model_ad(marka, m))
        model_sec = st.selectbox("Model", modeller, format_func=lambda m: model_ad(marka, m), key="t1_model")
        k_model   = k_marka[k_marka["model"] == model_sec].sort_values("variant")
        varyantlar = k_model["variant"].tolist()
        varyant   = st.selectbox("Varyant", varyantlar,
                                 index=varyantlar.index(k_model.loc[k_model["ilan"].idxmax(), "variant"]),
                                 key="t1_varyant")
        v_bilgi   = k_model[k_model["variant"] == varyant].iloc[0]
        renkler  = sorted(meta["kategoriler"]["color"], key=lambda r: RENK_AD.get(r, r))
        renk     = st.selectbox("Renk", renkler, format_func=lambda r: RENK_AD.get(r, r),
                                index=renkler.index("White") if "White" in renkler else 0,
                                key="t1_renk")

    with sag:
        yil     = st.number_input("Model yılı", min_value=1995, max_value=REFERANS_YILI,
                                   value=int(v_bilgi["yil_max"]), step=1, key="t1_yil")
        km      = st.number_input("Kilometre", min_value=0, max_value=1_000_000,
                                   value=100_000, step=5_000, key="t1_km")
        sehirler = meta["kategoriler"]["city"]
        sehir    = st.selectbox("Şehir", sehirler,
                                index=sehirler.index("İstanbul") if "İstanbul" in sehirler else 0,
                                key="t1_sehir")

    satir      = ham_girdiden(marka, model_sec, varyant, yil, km, renk, sehir)
    log_tahmin, katki, taban = tahmin_et(lgbm_model, meta, satir)
    q10, q90   = meta["aralik_log"]

    st.divider()
    metric_row([{
        "label":   "Tahmini ilan fiyatı",
        "value":   tl(np.exp(log_tahmin)),
        "tooltip": (f"LightGBM modeli · R²=0.97 · Ortanca hata %{meta['test_mdape']:.1f}<br>"
                    f"Eğitim: 200.764 ilan · Test: 50.191 ilan"),
    }])
    st.write(
        f"Olası aralık: **{tl(np.exp(log_tahmin + q10))} – {tl(np.exp(log_tahmin + q90))}**  \n"
        f"<small>Benzer test ilanlarının %80'inin gerçek fiyatı bu aralıkta kaldı. "
        f"Modelin ortanca hatası %{meta['test_mdape']:.1f}.</small>",
        unsafe_allow_html=True,
    )

    hacim = satir["motor_hacmi"].iloc[0]
    st.caption(
        f"Varyant metninden türetilen bilgiler: yakıt **{satir['yakit_tipi'].iloc[0]}** · "
        f"motor hacmi **{'bilinmiyor' if pd.isna(hacim) else f'{hacim:.1f} L'}** · "
        f"yaş **{int(satir['yas'].iloc[0])}**"
    )

    if not (v_bilgi["yil_min"] <= yil <= v_bilgi["yil_max"]):
        st.warning(f"Bu varyant veride yalnızca {int(v_bilgi['yil_min'])}–{int(v_bilgi['yil_max'])} "
                   f"model yıllarında var; {yil} için tahmin daha belirsiz.")
    if v_bilgi["ilan"] < 20:
        st.warning(f"Bu varyant için eğitim verisinde yalnızca {int(v_bilgi['ilan'])} ilan var; tahmin daha belirsiz.")
    if km >= KM_CAP:
        st.info("Veride kilometre 300.000'de kırpılmış; 300.000 üstü araçlar \"300.000+\" olarak değerlendirildi.")

    st.subheader("Bu fiyata en çok ne etki etti?")
    gruplu = katki.groupby(lambda o: OZELLIK_AD[o]).sum()
    etki   = (np.exp(gruplu) - 1) * 100
    etki   = etki.reindex(etki.abs().sort_values(ascending=False).index).head(6)
    st.caption(
        f"Modelin tüm ilanlar için başlangıç noktası {tl(np.exp(taban))}. "
        "Her satır, o özelliğin tahmini yüzde kaç yukarı (+) ya da aşağı (−) çektiğini gösterir."
    )
    etki_df = pd.DataFrame({"Özellik": etki.index, "Etki": etki.values})
    etki_df["yon"] = etki_df["Etki"].apply(lambda x: "Artırır ↑" if x >= 0 else "Düşürür ↓")
    katki_bar = (
        alt.Chart(etki_df)
        .mark_bar(cornerRadiusTopRight=4, cornerRadiusBottomRight=4,
                  cornerRadiusTopLeft=4, cornerRadiusBottomLeft=4)
        .encode(
            x=alt.X("Etki:Q", title="Fiyata etkisi (%)", axis=alt.Axis(format="+.0f")),
            y=alt.Y("Özellik:N", sort="-x", title=""),
            color=alt.Color(
                "yon:N",
                scale=alt.Scale(domain=["Artırır ↑", "Düşürür ↓"],
                                range=["#22c55e", "#ef4444"]),
                legend=alt.Legend(title=""),
            ),
            tooltip=[
                alt.Tooltip("Özellik:N", title="Özellik"),
                alt.Tooltip("Etki:Q",    title="Etki (%)", format="+.1f"),
            ],
        )
        .properties(height=240)
    )
    st.altair_chart(katki_bar, use_container_width=True)

    st.divider()
    st.caption(
        "⚠ Eğitim amaçlı bir modeldir. Aralık 2025 ilan fiyatlarından öğrenilmiştir; tahmin bir **ilan "
        "fiyatıdır**, gerçekleşen satış fiyatı değildir. Hasar/boya, vites ve donanım ayrıntıları modelde "
        "yoktur. Veri kaynağı: Kaggle, *Turkey Used Cars Marketplace December 2025*."
    )


# ════════════════════════════════════════════════════════════════════════════
#  TAB 2 — Değer Kaybı Analizi
# ════════════════════════════════════════════════════════════════════════════
if tab2 is not None:
    with tab2:
        st.subheader("Değer Kaybı Analizi")
        st.write("Bir marka ve model seç — aynı araç farklı model yıllarında ne kadar ediyor görürsün.")

        if veri is None:
            st.warning("İşlenmiş veri bulunamadı. `python src/temizle.py` çalıştırılmalı.")
            st.stop()

        col_m, col_n = st.columns(2)
        with col_m:
            markalar2 = sorted(veri["brand"].unique(), key=marka_ad)
            marka2    = st.selectbox("Marka", markalar2, format_func=marka_ad,
                                     index=markalar2.index("volkswagen") if "volkswagen" in markalar2 else 0,
                                     key="t2_marka")
        with col_n:
            modeller2 = sorted(veri[veri["brand"] == marka2]["model"].unique(),
                               key=lambda m: model_ad(marka2, m))
            model2    = st.selectbox("Model", modeller2, format_func=lambda m: model_ad(marka2, m),
                                     key="t2_model")

        alt_veri = veri[(veri["brand"] == marka2) & (veri["model"] == model2)].copy()
        istatistik = (
            alt_veri.groupby("year")["price"]
            .agg(medyan="median", q25=lambda x: x.quantile(0.25),
                 q75=lambda x: x.quantile(0.75), ilan="count")
            .reset_index()
        )
        istatistik = istatistik[istatistik["ilan"] >= 8].sort_values("year")

        if len(istatistik) < 2:
            st.info("Bu model için yeterli yıl verisi yok (en az 2 yıl, yılda en az 8 ilan gerekli).")
        else:
            # Özet metrikler
            en_yeni_yil    = istatistik["year"].max()
            en_eski_yil    = istatistik["year"].min()
            en_yeni_fiyat  = istatistik.loc[istatistik["year"] == en_yeni_yil, "medyan"].iloc[0]
            en_eski_fiyat  = istatistik.loc[istatistik["year"] == en_eski_yil, "medyan"].iloc[0]
            toplam_kayip   = (1 - en_eski_fiyat / en_yeni_fiyat) * 100
            yillik_kayip   = toplam_kayip / max(en_yeni_yil - en_eski_yil, 1)
            toplam_ilan    = istatistik["ilan"].sum()

            en_yeni_ilan = int(istatistik.loc[istatistik["year"] == en_yeni_yil, "ilan"].iloc[0])
            en_eski_ilan = int(istatistik.loc[istatistik["year"] == en_eski_yil, "ilan"].iloc[0])
            metric_row([
                {"label": "En yeni yıl",          "value": str(en_yeni_yil),
                 "delta": tl(en_yeni_fiyat),       "delta_color": "off",
                 "tooltip": f"{en_yeni_yil} model yılı ortanca fiyatı<br>{en_yeni_ilan} ilan üzerinden"},
                {"label": "En eski yıl",           "value": str(en_eski_yil),
                 "delta": tl(en_eski_fiyat),       "delta_color": "off",
                 "tooltip": f"{en_eski_yil} model yılı ortanca fiyatı<br>{en_eski_ilan} ilan üzerinden"},
                {"label": "Toplam değer kaybı",    "value": f"%{toplam_kayip:.0f}",
                 "tooltip": (f"{tl(en_yeni_fiyat)} → {tl(en_eski_fiyat)}<br>"
                             f"{en_yeni_yil}–{en_eski_yil} arası · {toplam_ilan} ilan")},
                {"label": "Yıllık ortalama kayıp", "value": f"%{yillik_kayip:.1f}",
                 "tooltip": (f"{toplam_kayip:.1f}% ÷ {en_yeni_yil - en_eski_yil} yıl<br>"
                             f"Yılda ortalama bu kadar değer kaybeder")},
            ])

            # Grafik — bant (q25–q75) + medyan çizgisi
            bant = (
                alt.Chart(istatistik)
                .mark_area(opacity=0.18, color="#38bdf8")
                .encode(
                    x=alt.X("year:O", title="Model Yılı", axis=alt.Axis(labelAngle=0)),
                    y=alt.Y("q25:Q", title="Fiyat (TL)", axis=alt.Axis(format="~s")),
                    y2="q75:Q",
                )
            )
            cizgi = (
                alt.Chart(istatistik)
                .mark_line(color="#38bdf8", strokeWidth=3, point=alt.OverlayMarkDef(color="#38bdf8", size=60))
                .encode(
                    x=alt.X("year:O"),
                    y=alt.Y("medyan:Q"),
                    tooltip=[
                        alt.Tooltip("year:O",   title="Yıl"),
                        alt.Tooltip("medyan:Q", title="Ortanca Fiyat", format=",.0f"),
                        alt.Tooltip("q25:Q",    title="Alt %25",       format=",.0f"),
                        alt.Tooltip("q75:Q",    title="Üst %75",       format=",.0f"),
                        alt.Tooltip("ilan:Q",   title="İlan Sayısı"),
                    ],
                )
            )
            st.altair_chart((bant + cizgi).properties(height=320), use_container_width=True)
            st.caption(
                "Mavi bant: ilanların orta %50'si (q25–q75). Çizgi: ortanca fiyat. "
                f"Toplam {toplam_ilan:,} ilan. Tek zaman kesiti (Aralık 2025) — "
                "farklı yıllardaki araçlar karşılaştırılıyor, zaman serisi değil."
            )

            # Detay tablosu
            with st.expander("Yıl bazında detay tablosu"):
                tablo = istatistik[["year", "medyan", "q25", "q75", "ilan"]].copy()
                tablo.columns = ["Yıl", "Ortanca Fiyat", "Alt %25", "Üst %75", "İlan"]
                tablo = tablo.sort_values("Yıl", ascending=False)
                for col in ["Ortanca Fiyat", "Alt %25", "Üst %75"]:
                    tablo[col] = tablo[col].apply(lambda x: f"{x:,.0f} TL")
                st.dataframe(tablo.reset_index(drop=True), use_container_width=True, hide_index=True)


# ════════════════════════════════════════════════════════════════════════════
#  TAB 3 — Fırsat Dedektörü
# ════════════════════════════════════════════════════════════════════════════
if tab3 is not None:
    with tab3:
        st.subheader("Fırsat Dedektörü")
        st.write(
            "Baktığın ilanın fiyatını gir — benzer araçların piyasadaki dağılımına göre "
            "ne kadar iyi bir fırsat olduğunu söyleyelim."
        )

        if veri is None:
            st.warning("İşlenmiş veri bulunamadı. `python src/temizle.py` çalıştırılmalı.")
            st.stop()

        fa, fb = st.columns(2)
        with fa:
            markalar3 = sorted(veri["brand"].unique(), key=marka_ad)
            marka3    = st.selectbox("Marka", markalar3, format_func=marka_ad,
                                     index=markalar3.index("volkswagen") if "volkswagen" in markalar3 else 0,
                                     key="t3_marka")
            modeller3 = sorted(veri[veri["brand"] == marka3]["model"].unique(),
                               key=lambda m: model_ad(marka3, m))
            model3    = st.selectbox("Model", modeller3, format_func=lambda m: model_ad(marka3, m),
                                     key="t3_model")
        with fb:
            yil3      = st.number_input("Model yılı", min_value=1995, max_value=REFERANS_YILI,
                                         value=2018, step=1, key="t3_yil")
            km3       = st.number_input("Kilometre", min_value=0, max_value=1_000_000,
                                         value=120_000, step=5_000, key="t3_km")

        ilan_fiyati = st.number_input(
            "İlandaki fiyat (TL)", min_value=50_000, max_value=50_000_000,
            value=500_000, step=10_000, key="t3_fiyat",
            help="Baktığın ilanın satıcının istediği fiyatı"
        )

        # Benzer araç filtresi — yıl ±2, km ±50k; yetmezse genişlet
        def benzer_bul(df, brand, mdl, year, km_val, yil_tolerans=2, km_tolerans=50_000):
            return df[
                (df["brand"] == brand) &
                (df["model"] == mdl) &
                (df["year"].between(year - yil_tolerans, year + yil_tolerans)) &
                (df["km"].between(max(0, km_val - km_tolerans), km_val + km_tolerans))
            ]

        benzer = benzer_bul(veri, marka3, model3, yil3, km3)

        # Yeterli veri yoksa kriterleri genişlet
        if len(benzer) < 15:
            benzer = benzer_bul(veri, marka3, model3, yil3, km3, yil_tolerans=3, km_tolerans=80_000)
        genisletildi = len(benzer_bul(veri, marka3, model3, yil3, km3)) < 15 and len(benzer) >= 15

        if len(benzer) < 5:
            st.warning(
                f"Bu marka/model/yıl kombinasyonu için yeterli benzer ilan bulunamadı "
                f"({len(benzer)} ilan). Farklı yıl veya model dene."
            )
        else:
            percentil = (benzer["price"] < ilan_fiyati).mean() * 100  # kaçından ucuz (0=en ucuz)

            # Etiket
            if percentil <= 15:
                etiket = "Harika Fırsat 🔥"
            elif percentil <= 35:
                etiket = "İyi Fırsat ✅"
            elif percentil <= 65:
                etiket = "Piyasa Fiyatı ⚖️"
            elif percentil <= 85:
                etiket = "Biraz Pahalı ⚠️"
            else:
                etiket = "Pahalı ❌"

            renk_etiket = RENK_FIRSAT[etiket]
            ortanca     = benzer["price"].median()
            fark_pct    = (ilan_fiyati - ortanca) / ortanca * 100
            fark_tl     = ilan_fiyati - ortanca

            # Büyük etiket
            st.markdown(
                f"<div class='firsat-etiket' style='color:{renk_etiket}'>{etiket}</div>",
                unsafe_allow_html=True,
            )

            yil_pm = 3 if genisletildi else 2
            km_pm  = 80_000 if genisletildi else 50_000
            metric_row([
                {"label":   "İlan fiyatı",
                 "value":   tl(ilan_fiyati),
                 "tooltip": "Sorguladığınız ilanın fiyatı<br>Piyasa karşılaştırması bu değer üzerinden yapılır"},
                {"label":   "Benzer araç ortancası",
                 "value":   tl(ortanca),
                 "delta":   f"{fark_pct:+.1f}%  ({tl(abs(fark_tl))} {'fazla' if fark_tl > 0 else 'az'})",
                 "delta_color": "inverse",
                 "tooltip": (f"{len(benzer)} benzer ilanın ortanca fiyatı<br>"
                             f"Ortanca, aykırı değerlerden etkilenmez")},
                {"label":   "Benzer ilanlar",
                 "value":   f"{len(benzer):,}",
                 "delta":   "(kriter genişletildi)" if genisletildi else None,
                 "delta_color": "off",
                 "tooltip": (f"±{yil_pm} yıl model yılı · ±{km_pm:,} km filtresi"
                             + ("<br>Yeterli ilan için otomatik genişletildi" if genisletildi else ""))},
            ])

            st.caption(
                f"Benzer ilan: {marka_ad(marka3)} {model_ad(marka3, model3)}, "
                f"{yil3 - (3 if genisletildi else 2)}–{yil3 + (3 if genisletildi else 2)} model yılı, "
                f"{max(0, km3 - (80_000 if genisletildi else 50_000)):,}–"
                f"{km3 + (80_000 if genisletildi else 50_000):,} km aralığı."
            )

            # Dağılım histogramı
            st.write("**Benzer araçların fiyat dağılımı**")
            _bins           = pd.cut(benzer["price"], bins=25)
            _bins.name      = "aralik"
            hist_df         = benzer.groupby(_bins, observed=True)["price"].count().reset_index()
            hist_df.columns = ["aralik", "ilan"]
            hist_df["merkez"]   = np.array([iv.mid for iv in hist_df["aralik"]], dtype=float)
            _dist               = (hist_df["merkez"] - ilan_fiyati).abs()
            hist_df["isaretli"] = (_dist == _dist.min())

            bar = (
                alt.Chart(hist_df)
                .mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
                .encode(
                    x=alt.X("merkez:Q", title="Fiyat (TL)", axis=alt.Axis(format="~s")),
                    y=alt.Y("ilan:Q",   title="İlan Sayısı"),
                    color=alt.condition(
                        alt.datum.isaretli,
                        alt.value("#ef4444"),   # kırmızı = seçilen fiyat aralığı
                        alt.value("#38bdf8"),   # mavi = diğerleri
                    ),
                    tooltip=[
                        alt.Tooltip("merkez:Q", title="Fiyat (~)", format=",.0f"),
                        alt.Tooltip("ilan:Q",   title="İlan"),
                    ],
                )
                .properties(height=280)
            )

            # Dikey çizgi — ilan fiyatı
            cizgi_df = pd.DataFrame({"fiyat": [ilan_fiyati]})
            cizgi = (
                alt.Chart(cizgi_df)
                .mark_rule(color="#ef4444", strokeWidth=2, strokeDash=[6, 3])
                .encode(x=alt.X("fiyat:Q"))
            )
            st.altair_chart(bar + cizgi, use_container_width=True)

            if fark_tl > 0:
                _pct_metin = f"%{percentil:.0f}'inden pahalı"
            else:
                _pct_metin = f"%{100 - percentil:.0f}'inden ucuz"
            st.caption(
                f"Kırmızı çizgi: girilen ilan fiyatı ({tl(ilan_fiyati)}). "
                f"Bu ilan, benzer araçların {_pct_metin}."
            )

            with st.expander("Benzer ilanların özeti"):
                ozet = benzer["price"].describe(percentiles=[.1, .25, .5, .75, .9])
                ozet_df = pd.DataFrame({
                    "İstatistik": ["En ucuz", "Alt %10", "Alt %25", "Ortanca", "Üst %75", "Üst %90", "En pahalı"],
                    "Fiyat": [
                        tl(ozet["min"]),  tl(ozet["10%"]),  tl(ozet["25%"]),
                        tl(ozet["50%"]),  tl(ozet["75%"]),  tl(ozet["90%"]),  tl(ozet["max"]),
                    ]
                })
                st.dataframe(ozet_df, use_container_width=True, hide_index=True)


# ════════════════════════════════════════════════════════════════════════════
#  TAB 4 — Piyasa Genel Bakış
# ════════════════════════════════════════════════════════════════════════════
with tab4:
    st.subheader("Piyasa Genel Bakış")
    if veri is None:
        st.warning("İşlenmiş veri bulunamadı.")
    else:
        top3_marka = veri["brand"].value_counts().head(3)
        top3_sehir = veri["city"].value_counts().head(3)
        metric_row([
            {"label":   "Toplam ilan",
             "value":   f"{len(veri):,}",
             "tooltip": "Aralık 2025 kesiti · Ham: 253.344<br>Temizleme: eksik/aykırı değerler çıkarıldı"},
            {"label":   "Marka",
             "value":   f"{veri['brand'].nunique()}",
             "tooltip": (f"En çok: {marka_ad(top3_marka.index[0])} ({top3_marka.iloc[0]:,})<br>"
                         f"{marka_ad(top3_marka.index[1])} · {marka_ad(top3_marka.index[2])}")},
            {"label":   "Model",
             "value":   f"{veri['model'].nunique()}",
             "tooltip": "Tüm markalar dahil benzersiz model sayısı"},
            {"label":   "Şehir",
             "value":   f"{veri['city'].nunique()}",
             "tooltip": (f"En çok: {top3_sehir.index[0]} ({top3_sehir.iloc[0]:,})<br>"
                         f"{top3_sehir.index[1]} · {top3_sehir.index[2]}")},
        ])

        col_l, col_r = st.columns(2)

        with col_l:
            st.write("**En çok ilan veren 15 marka**")
            marka_df = veri["brand"].value_counts().head(15).reset_index()
            marka_df.columns = ["brand", "ilan"]
            marka_df["Marka"] = marka_df["brand"].apply(marka_ad)
            marka_chart = (
                alt.Chart(marka_df)
                .mark_bar(color="#38bdf8")
                .encode(
                    x=alt.X("ilan:Q", title="İlan Sayısı"),
                    y=alt.Y("Marka:N", sort="-x", title=""),
                    tooltip=[alt.Tooltip("Marka:N"), alt.Tooltip("ilan:Q", title="İlan")],
                )
                .properties(height=380)
            )
            st.altair_chart(marka_chart, use_container_width=True)

        with col_r:
            st.write("**Yakıt tipi dağılımı**")
            yakit_df = veri["yakit_tipi"].value_counts().reset_index()
            yakit_df.columns = ["yakit", "ilan"]
            pie = (
                alt.Chart(yakit_df)
                .mark_arc(innerRadius=55)
                .encode(
                    theta="ilan:Q",
                    color=alt.Color("yakit:N", legend=alt.Legend(title="")),
                    tooltip=[
                        alt.Tooltip("yakit:N", title="Yakıt"),
                        alt.Tooltip("ilan:Q", title="İlan"),
                    ],
                )
                .properties(height=240)
            )
            st.altair_chart(pie, use_container_width=True)

            st.write("**Yıl bazında ilan sayısı**")
            yil_df = veri[veri["year"] >= 2005]["year"].value_counts().sort_index().reset_index()
            yil_df.columns = ["yil", "ilan"]
            yil_chart = (
                alt.Chart(yil_df)
                .mark_bar(color="#38bdf8")
                .encode(
                    x=alt.X("yil:O", title="Model Yılı", axis=alt.Axis(labelAngle=-45)),
                    y=alt.Y("ilan:Q", title="İlan"),
                    tooltip=[alt.Tooltip("yil:O", title="Yıl"), alt.Tooltip("ilan:Q", title="İlan")],
                )
                .properties(height=220)
            )
            st.altair_chart(yil_chart, use_container_width=True)

        st.write("**Şehir bazında ilan sayısı (Top 15)**")
        sehir_df = veri["city"].value_counts().head(15).reset_index()
        sehir_df.columns = ["sehir", "ilan"]
        sehir_chart = (
            alt.Chart(sehir_df)
            .mark_bar(color="#0ea5e9")
            .encode(
                x=alt.X("sehir:N", sort="-y", title="", axis=alt.Axis(labelAngle=-35)),
                y=alt.Y("ilan:Q", title="İlan Sayısı"),
                tooltip=[alt.Tooltip("sehir:N", title="Şehir"), alt.Tooltip("ilan:Q", title="İlan")],
            )
            .properties(height=260)
        )
        st.altair_chart(sehir_chart, use_container_width=True)


# ════════════════════════════════════════════════════════════════════════════
#  TAB 5 — En İyi Fırsatlar
# ════════════════════════════════════════════════════════════════════════════
if tab5 is not None:
    with tab5:
        st.subheader("En İyi Fırsatlar")
        st.write(
            "Aynı marka/model/yıl grubunun piyasa medyanına göre en az %15 indirimli "
            "araçlar — en az 15 benzer ilandan oluşan gruplarda."
        )

        if veri is None:
            st.warning("İşlenmiş veri bulunamadı.")
        else:
            firsat_df = hesapla_firsatlar(veri)

            cf1, cf2, cf3 = st.columns(3)
            with cf1:
                f_markalar = ["Tümü"] + sorted(firsat_df["brand"].unique(), key=marka_ad)
                f_marka = st.selectbox(
                    "Marka filtrele", f_markalar,
                    format_func=lambda x: "Tümü" if x == "Tümü" else marka_ad(x),
                    key="f5_marka",
                )
            with cf2:
                min_indirim = st.slider("Min. indirim %", 15, 50, 20, key="f5_indirim")
            with cf3:
                goster_sayi = st.selectbox("Göster", [20, 50, 100], key="f5_sayi")

            goster_df = firsat_df.copy()
            if f_marka != "Tümü":
                goster_df = goster_df[goster_df["brand"] == f_marka]
            goster_df = goster_df[goster_df["indirim_pct"] >= min_indirim]
            goster_df = goster_df.sort_values("indirim_pct", ascending=False)
            toplam_firsat = len(goster_df)
            goster_df = goster_df.head(goster_sayi)

            metric_row([{
                "label":   "Bulunan fırsat",
                "value":   f"{toplam_firsat:,}",
                "delta":   f"İlk {len(goster_df)} gösteriliyor" if toplam_firsat > goster_sayi else None,
                "delta_color": "off",
                "tooltip": (f"Min. %{min_indirim} indirim eşiği uygulandı<br>"
                            f"Maks. %60 üstü filtrelendi (hata/dolandırıcılık filtresi)<br>"
                            f"Her grup için min. 15 benzer ilan şartı"),
            }])

            if len(goster_df) == 0:
                st.info("Bu kriterlerde fırsat bulunamadı — filtreleri gevşet.")
            else:
                tablo = goster_df.copy()
                tablo["Marka"]      = tablo["brand"].apply(marka_ad)
                tablo["Model"]      = tablo.apply(lambda r: model_ad(r["brand"], r["model"]), axis=1)
                tablo["Yıl"]        = tablo["year"].astype(int)
                tablo["KM"]         = tablo["km"].apply(lambda x: f"{x:,.0f}")
                tablo["Şehir"]      = tablo["city"]
                tablo["Yakıt"]      = tablo["yakit_tipi"]
                tablo["Fiyat"]      = tablo["price"].apply(tl)
                tablo["Piyasa Med."]= tablo["grup_median"].apply(tl)
                tablo["İndirim"]    = tablo["indirim_pct"].apply(lambda x: f"%{x:.0f}")
                st.dataframe(
                    tablo[["Marka","Model","Yıl","KM","Şehir","Yakıt","Fiyat","Piyasa Med.","İndirim"]]
                    .reset_index(drop=True),
                    use_container_width=True, hide_index=True,
                )
                st.caption(
                    "Aralık 2025 verisi. Fiyatlar ilan fiyatıdır; gerçek satış farklı olabilir. "
                    "İndirim = (piyasa medyanı − ilan fiyatı) / piyasa medyanı."
                )


# ════════════════════════════════════════════════════════════════════════════
#  TAB 6 — Marka Karşılaştırma
# ════════════════════════════════════════════════════════════════════════════
if tab6 is not None:
    with tab6:
        st.subheader("Marka Karşılaştırma")
        st.write("2–4 markayı aynı grafikte karşılaştır — hangi marka daha az değer kaybediyor?")

        if veri is None:
            st.warning("İşlenmiş veri bulunamadı.")
        else:
            markalar_k = sorted(veri["brand"].unique(), key=marka_ad)
            default_k  = [m for m in ["volkswagen", "toyota", "renault"] if m in markalar_k][:2]
            secili     = st.multiselect(
                "Karşılaştırılacak markalar (2–4)",
                markalar_k,
                default=default_k,
                format_func=marka_ad,
                max_selections=4,
                key="k6_markalar",
            )

            if len(secili) < 2:
                st.info("En az 2 marka seç.")
            else:
                karsi_veri  = veri[veri["brand"].isin(secili)]
                karsi_istat = (
                    karsi_veri.groupby(["brand", "year"])["price"]
                    .agg(medyan="median", ilan="count")
                    .reset_index()
                )
                karsi_istat = karsi_istat[karsi_istat["ilan"] >= 5]
                karsi_istat["Marka"] = karsi_istat["brand"].apply(marka_ad)

                cizgi = (
                    alt.Chart(karsi_istat)
                    .mark_line(point=True, strokeWidth=2.5)
                    .encode(
                        x=alt.X("year:O", title="Model Yılı", axis=alt.Axis(labelAngle=0)),
                        y=alt.Y("medyan:Q", title="Ortanca Fiyat (TL)", axis=alt.Axis(format="~s")),
                        color=alt.Color(
                            "Marka:N",
                            legend=alt.Legend(title="Marka"),
                            scale=alt.Scale(scheme="tableau10"),
                        ),
                        tooltip=[
                            alt.Tooltip("Marka:N",  title="Marka"),
                            alt.Tooltip("year:O",   title="Yıl"),
                            alt.Tooltip("medyan:Q", title="Ortanca Fiyat", format=",.0f"),
                            alt.Tooltip("ilan:Q",   title="İlan Sayısı"),
                        ],
                    )
                    .properties(height=400)
                )
                st.altair_chart(cizgi, use_container_width=True)
                st.caption(
                    "Tek zaman kesiti (Aralık 2025). Farklı model yıllarındaki araçların ilan fiyatları "
                    "karşılaştırılıyor — zaman serisi değil."
                )

                with st.expander("Özet tablo"):
                    ozet = (
                        karsi_veri.groupby("brand")["price"]
                        .agg(ilan="count", med_fiyat="median", min_fiyat="min", max_fiyat="max")
                        .reset_index()
                    )
                    ozet["Marka"]          = ozet["brand"].apply(marka_ad)
                    ozet["Ortanca Fiyat"]  = ozet["med_fiyat"].apply(tl)
                    ozet["En Ucuz"]        = ozet["min_fiyat"].apply(tl)
                    ozet["En Pahalı"]      = ozet["max_fiyat"].apply(tl)
                    st.dataframe(
                        ozet[["Marka","ilan","Ortanca Fiyat","En Ucuz","En Pahalı"]]
                        .rename(columns={"ilan": "İlan"})
                        .reset_index(drop=True),
                        use_container_width=True, hide_index=True,
                    )


# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="araçmetrik-footer">
  <strong>OtoPuls</strong> · Veri: Kaggle <em>Turkey Used Cars Marketplace December 2025</em><br>
  250.955 ilan · Aralık 2025 kesiti · Eğitim amaçlı proje — yatırım tavsiyesi değildir.<br>
  Fiyatlar ilan fiyatıdır; gerçekleşen satış fiyatını yansıtmayabilir.
</div>
""", unsafe_allow_html=True)
