"""
kasa.py — Kasa tipi ve dört çeker bilgisini model adından ve paket (variant) metninden çıkarır.

Veri setinde kasa tipi sütunu yoktur ve yalnız "Otomobil" kategorisi vardır (SUV / arazi aracı yok).
Her model için olası kasalar elle yazılmıştır; listenin ilki modelin Türkiye'de en yaygın
kasası varsayılır (varsayım, kaynaklı değil). Paket adında kasa geçiyorsa ("A3 Sedan",
"Sportback", "Avant", "Coupe") o kasa kullanılır; geçmiyorsa ilk kasa. Örnek: paket adında
kasa yazmayan bir Egea ilanı Sedan sayılır, Egea Hatchback de olsa ilandan anlaşılamaz.
"""

import pandas as pd

HB, SD, SW, CP, MPV = "Hatchback", "Sedan", "Station wagon", "Coupe / Cabrio", "MPV (aile)"
KASALAR = [HB, SD, SW, CP, MPV]

MODEL_KASA = {
    "audi": {"a1": [HB], "a3": [HB, SD, CP], "a4": [SD, SW], "a5": [CP, HB], "a6": [SD, SW],
             "a7": [HB], "a8": [SD]},
    "bmw": {"1": [HB], "2": [CP, MPV, SD], "3": [SD, SW, HB, CP], "4": [CP, SD], "5": [SD, SW, HB],
            "6": [CP, SD], "7": [SD], "i": [SD, HB, CP], "m": [SD, CP], "z": [CP]},
    "chevrolet": {"aveo": [HB, SD], "cruze": [SD, HB], "kalos": [HB, SD], "lacetti": [SD, HB],
                  "spark": [HB]},
    "citroen": {"c": [SD], "c1": [HB], "c2": [HB], "c3": [HB], "c4": [HB, SD], "c5": [SD, SW],
                "saxo": [HB], "xsara": [HB]},
    "dacia": {"jogger": [MPV], "lodgy": [MPV], "sandero": [HB], "solenza": [SD]},
    "fiat": {"500": [HB, CP], "albea": [SD], "brava": [HB], "bravo": [HB], "egea": [SD, HB, SW],
             "linea": [SD], "marea": [SD, SW], "palio": [HB, SW], "panda": [HB], "punto": [HB],
             "siena": [SD], "uno": [HB]},
    "ford": {"c": [MPV], "fiesta": [HB, SD], "focus": [HB, SD, SW], "fusion": [HB], "mondeo": [SD, SW]},
    "honda": {"accord": [SD], "city": [SD], "civic": [SD, HB], "jazz": [HB]},
    "hyundai": {"accent": [SD, HB], "getz": [HB], "i10": [HB], "i20": [HB], "i30": [HB, SW],
                "matrix": [MPV]},
    "kia": {"ceed": [HB, SW], "cerato": [SD], "picanto": [HB], "rio": [HB, SD]},
    "mazda": {"3": [HB, SD], "323": [SD, HB], "626": [SD]},
    "mercedes": {"a": [HB, SD], "b": [MPV], "c": [SD, SW, CP], "cla": [SD, SW], "clk": [CP],
                 "cls": [SD], "e": [SD, SW, CP], "s": [SD]},
    "mini": {"cooper": [HB, CP]},
    "mitsubishi": {"carisma": [SD], "colt": [HB], "lancer": [SD]},
    "nissan": {"almera": [SD, HB], "micra": [HB], "note": [MPV], "primera": [SD]},
    "opel": {"astra": [HB, SD, SW], "corsa": [HB], "insignia": [SD, SW], "vectra": [SD, SW]},
    "peugeot": {"106": [HB], "206": [HB, SD], "207": [HB], "208": [HB], "301": [SD], "306": [HB],
                "307": [HB, SW], "308": [HB, SW], "406": [SD], "407": [SD, SW], "508": [SD, SW]},
    "porsche": {"911": [CP], "panamera": [HB], "taycan": [SD]},
    "renault": {"clio": [HB, SD, SW], "fluence": [SD], "laguna": [HB, SW], "latitude": [SD],
                "megane": [HB, SD, SW], "scenic": [MPV], "symbol": [SD], "taliant": [SD],
                "talisman": [SD, SW]},
    "seat": {"altea": [MPV], "cordoba": [SD], "ibiza": [HB], "leon": [HB, SW], "toledo": [SD]},
    "skoda": {"fabia": [HB, SW], "favorit": [HB], "felicia": [HB], "octavia": [SD, SW], "rapid": [SD],
              "roomster": [MPV], "scala": [HB], "superb": [SD, SW]},
    "tesla": {"model": [SD]},
    "toyota": {"auris": [HB], "corolla": [SD], "yaris": [HB]},
    "volkswagen": {"arteon": [SD], "beetle": [HB, CP], "bora": [SD], "golf": [HB, SW], "jetta": [SD],
                   "passat": [SD, SW], "polo": [HB, SD], "scirocco": [CP], "vw": [SD]},
    "volvo": {"s40": [SD], "s60": [SD], "s80": [SD], "s90": [SD], "v40": [HB]},
}

# Paket adında geçerse kasayı kesinleştiren sözcükler (sıra önemli: ilk eşleşen kazanır).
ANAHTAR = [
    (r"active tourer|gran tourer|picasso", MPV),
    (r"gran coupe", SD),
    (r"cabrio|roadster|coupe", CP),
    (r"\bsedan\b", SD),
    (r"sportback|hatchback|\bhb\b|\bgt\b|gran turismo", HB),
    (r"\bavant\b|grandtour|sports tourer|\bsw\b|\bsportwagon\b|\bstation\b", SW),
]
# BMW'de "Touring" station wagon demektir; Mazda'da donanım adıdır.
BMW_TOURING = r"\btouring\b"

DORT_CEKER = r"xdrive|quattro|4matic|4motion|4x4|\bawd\b|\b4wd\b"


def kasa_sutunu(df):
    """Her ilanın kasa tipi: paket adındaki sözcükten, yoksa modelin ilk (en yaygın) kasası."""
    temel = [MODEL_KASA.get(b, {}).get(m, [SD])[0] for b, m in zip(df["brand"], df["model"])]
    out = pd.Series(temel, index=df.index, dtype=object)
    v = df["variant"].fillna("").str.lower()
    belirli = pd.Series(False, index=df.index)
    for desen, kasa in ANAHTAR:
        m = ~belirli & v.str.contains(desen, regex=True)
        out[m] = kasa
        belirli |= m
    m = ~belirli & (df["brand"] == "bmw") & v.str.contains(BMW_TOURING, regex=True)
    out[m] = SW
    return out


def dort_ceker_sutunu(df):
    """Paket adında dört çeker işareti var mı (xDrive, quattro, 4Matic, 4Motion...)."""
    v = df["variant"].fillna("").str.lower()
    tesla_awd = (df["brand"] == "tesla") & v.str.contains(r"long range|performance|dual", regex=True)
    return (v.str.contains(DORT_CEKER, regex=True) | tesla_awd).to_numpy()


