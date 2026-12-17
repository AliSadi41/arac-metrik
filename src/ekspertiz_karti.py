"""Önerilen ilan için ekspertiz kağıdı görünümlü kart (HTML + üstten araç şeması SVG).
Streamlit'e bağımlı değildir; panel bunu st.html ile basar."""
from html import escape

from hasar import DIS_PARCALAR, DURUM_AD, ILK_KAZA_YILI, YAPISAL, bugunku_deger

MUREKKEP, KIRMIZI, TURUNCU, LOKAL, YESIL, GRI = "#1D3B8B", "#D6342C", "#E58A1F", "#FBE3C4", "#2E8B57", "#5B6577"
RENK = {"O": "#F4F7FB", "L": LOKAL, "B": TURUNCU, "D": KIRMIZI}

# üstten görünüş, 120 x 266 birimlik şema: sütun adı -> (x, y, w, h)
SEMA = {
    "on_tampon": (12, 0, 96, 12), "kaput": (16, 15, 88, 60), "sol_on_camurluk": (0, 18, 13, 56),
    "sag_on_camurluk": (107, 18, 13, 56), "tavan": (20, 112, 80, 78), "sol_on_kapi": (0, 80, 14, 58),
    "sol_arka_kapi": (0, 141, 14, 58), "sag_on_kapi": (106, 80, 14, 58), "sag_arka_kapi": (106, 141, 14, 58),
    "sol_arka_camurluk": (0, 202, 13, 44), "sag_arka_camurluk": (107, 202, 13, 44),
    "bagaj": (16, 214, 88, 36), "arka_tampon": (12, 253, 96, 12),
}

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@500;600;700&family=IBM+Plex+Sans+Condensed:wght@400;500;600;700&display=swap');
.ek-kagit{background:#fff;color:#111827;border:1px solid #CBD3DD;border-radius:6px;padding:18px 18px 16px;
  font-family:'IBM Plex Sans Condensed',sans-serif;font-variant-ligatures:no-common-ligatures;margin:.4rem 0 1rem}
.ek-ust{font:500 11px 'IBM Plex Mono',monospace;letter-spacing:.06em;color:#5B6577;text-transform:uppercase}
.ek-ad{font-size:30px;font-weight:700;line-height:1.1;margin:6px 0 2px;color:#111827}
.ek-alt{font-size:15px;color:#5B6577}
.ek-cizgi{border:0;border-top:1px solid #D5DBE3;margin:14px 0}
.ek-govde{display:flex;gap:18px;align-items:flex-start;flex-wrap:wrap}
.ek-sema{flex:0 0 auto}
.ek-sag{flex:1 1 150px;min-width:150px}
.ek-baslik{font:600 11px 'IBM Plex Mono',monospace;letter-spacing:.14em;color:#1D3B8B}
.ek-not{font-size:12px;color:#5B6577;margin-bottom:8px}
.ek-lejant{display:flex;align-items:center;gap:8px;font-size:14px;margin:5px 0;color:#111827}
.ek-kutu{width:14px;height:14px;border:1px solid #1D3B8B;border-radius:3px;display:inline-block}
.ek-sonuc{font-weight:600;font-size:15px;margin-top:10px}
.ek-damga{display:inline-block;margin-top:14px;transform:rotate(-7deg);border:2.5px solid #D6342C;border-radius:6px;
  padding:5px 12px;color:#D6342C;font:700 14px 'IBM Plex Mono',monospace;letter-spacing:.18em;text-align:center;line-height:1.25}
.ek-damga small{display:block;font-size:11px;letter-spacing:.08em;font-weight:600}
.ek-damga.var{border-color:#9A5B00;color:#9A5B00}
.ek-satir{display:flex;justify-content:space-between;align-items:baseline;border-bottom:1px dashed #E6EAF0;padding:7px 0;font-size:15px}
.ek-satir span:first-child{color:#5B6577}
.ek-satir b{font:700 15px 'IBM Plex Mono',monospace;color:#111827}
.ek-satir b.y{color:#2E8B57}.ek-satir b.g{color:#5B6577;font-weight:500}
.ek-uyari{background:#FFF6E8;color:#8A5300;border-radius:4px;padding:8px 12px;font-size:13.5px;font-weight:500;margin-top:10px}
.ek-puan{display:flex;justify-content:space-between;align-items:flex-end;margin-top:14px}
.ek-puan .n{font-size:52px;font-weight:700;color:#1D3B8B;line-height:1}
.ek-puan .n small{font-size:20px;color:#5B6577;font-weight:500;margin-left:4px}
.ek-puan .a{font-size:13px;color:#5B6577;text-align:right}
</style>
"""


def sema_svg(r, olcek=0.95):
    """İlanın 13 dış parçasını durumuna göre boyayan üstten araç şeması."""
    w, h = 120 * olcek, 266 * olcek
    k = olcek
    p = [f'<svg width="{w:.0f}" height="{h:.0f}" viewBox="0 0 {w:.1f} {h:.1f}" xmlns="http://www.w3.org/2000/svg" '
         f'role="img" aria-label="Ekspertiz şeması">',
         f'<rect x="{18 * k:.1f}" y="{78 * k:.1f}" width="{84 * k:.1f}" height="{32 * k:.1f}" rx="{6 * k:.1f}" fill="#DCE3EC"/>',
         f'<rect x="{18 * k:.1f}" y="{192 * k:.1f}" width="{84 * k:.1f}" height="{20 * k:.1f}" rx="{5 * k:.1f}" fill="#DCE3EC"/>']
    for sutun, (x, y, pw, ph) in SEMA.items():
        d = r[sutun]
        ad = f"{DIS_PARCALAR[sutun][0]}: {DURUM_AD[d]}"
        p.append(f'<rect x="{x * k:.1f}" y="{y * k:.1f}" width="{pw * k:.1f}" height="{ph * k:.1f}" rx="{3 * k:.1f}" '
                 f'fill="{RENK[d]}" stroke="{MUREKKEP}" stroke-width="1"><title>{escape(ad)}</title></rect>')
    p.append("</svg>")
    return "".join(p)


def _tl(x):
    return f"{x:,.0f} TL".replace(",", ".")


def kart_html(r, ad, alt, aday_sayisi, fiyat, piyasa, adil_fark, puan_metni, uyari_esigi):
    kodlar = [r[c] for c in DIS_PARCALAR]
    orijinal = kodlar.count("O")
    yapisal = [YAPISAL[c][0] for c in YAPISAL if r[c]]
    if orijinal == len(kodlar) and not yapisal:
        sonuc = f'<div class="ek-sonuc" style="color:{YESIL}">{len(kodlar)}/{len(kodlar)} parça orijinal</div>'
    else:
        sonuc = (f'<div class="ek-sonuc" style="color:#9A5B00">{len(kodlar) - orijinal} parçada işlem</div>'
                 + (f'<div class="ek-not" style="color:{KIRMIZI}">İşlemli: {escape(", ".join(yapisal))}</div>'
                    if yapisal else ""))
    if r["tramer_yil"] >= ILK_KAZA_YILI:
        bugun = round(float(bugunku_deger(r["tramer_tutar"], r["tramer_yil"])), -3)
        damga = (f'<div class="ek-damga var">TRAMER {int(r["tramer_yil"])}<small>{_tl(r["tramer_tutar"])} · '
                 f'bugün ≈ {_tl(bugun)}</small></div>')
    else:
        damga = '<div class="ek-damga">TRAMER<small>KAYDI YOK</small></div>'
    lejant = "".join(f'<div class="ek-lejant"><span class="ek-kutu" style="background:{RENK[k]}"></span>'
                     f'{k} &nbsp;{DURUM_AD[k]}</div>' for k in "OLBD")
    fark_tl = piyasa - fiyat
    fark_yazi = (f"−{_tl(fark_tl)} (%{adil_fark * 100:.0f})" if fark_tl >= 0
                 else f"+{_tl(-fark_tl)} (%{-adil_fark * 100:.0f} üstünde)")
    uyari = ('<div class="ek-uyari">Fark %{:.0f}\'i aşıyor: fiyatı satıcıyla teyit et, ilanı yakından incele.</div>'
             .format(uyari_esigi * 100) if adil_fark > uyari_esigi else "")
    return (
        CSS + '<div class="ek-kagit">'
        f'<div class="ek-ust">Önerilen ilan · {escape(aday_sayisi)} aday içinden</div>'
        f'<div class="ek-ad">{escape(ad)}</div><div class="ek-alt">{escape(alt)}</div>'
        '<hr class="ek-cizgi"><div class="ek-govde">'
        f'<div class="ek-sema">{sema_svg(r)}</div>'
        '<div class="ek-sag"><div class="ek-baslik">EKSPERTİZ</div><div class="ek-not">sentetik veri</div>'
        f'{lejant}{sonuc}{damga}</div></div>'
        '<hr class="ek-cizgi">'
        f'<div class="ek-satir"><span>İlan fiyatı</span><b>{_tl(fiyat)}</b></div>'
        f'<div class="ek-satir"><span>Tahmini piyasa değeri</span><b class="g">{_tl(piyasa)}</b></div>'
        f'<div class="ek-satir"><span>Fark</span><b class="{"y" if fark_tl >= 0 else ""}">{fark_yazi}</b></div>'
        f'{uyari}'
        f'<div class="ek-puan"><div><div class="ek-baslik">UYGUNLUK</div><div class="n">{puan_metni}</div></div>'
        '<div class="a">100\'e yaklaştıkça<br>önceliklerine uygun</div></div>'
        '</div>'
    )
