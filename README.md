# OtoPuls — Türkiye İkinci El Araç Piyasa Analizi

<p align="center">
  <a href="https://arac-metrik-pnvt2xmpxif4wsjwewvsvt.streamlit.app/" target="_blank">
    <img src="https://img.shields.io/badge/Canlı_Demo-Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white" alt="Streamlit App">
  </a>
  <a href="https://alisadi41.github.io/arac-metrik/" target="_blank">
    <img src="https://img.shields.io/badge/Teknik_Rehber-GitHub_Pages-0ea5e9?style=for-the-badge&logo=github&logoColor=white" alt="Teknik Rehber">
  </a>
  <img src="https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/LightGBM-R²_0.97-success?style=for-the-badge" alt="R²">
  <img src="https://img.shields.io/badge/Veri-250.955_ilan-blue?style=for-the-badge" alt="Veri">
</p>

<p align="center">
  Türkiye ikinci el otomobil piyasasını makine öğrenmesiyle analiz eden ve hangi ilanın alınacağını öneren karar destek uygulaması.<br>
  250 bin+ ilan · LightGBM (R²=0.97, ortanca hata %5.9) · AHP + TOPSIS ile dört adımlı ilan önerisi · 6 analiz sekmesi
</p>

---

## Özellikler

| Sekme | Ne yapar |
|---|---|
| 🎯 **Hangi İlanı Almalıyım?** | Bütçe ve filtreleri gir, ölçütleri ikişer ikişer karşılaştır → AHP ağırlıkları, TOPSIS sıralaması, önerilen ilan, "neden bu ilan" açıklaması ve duyarlılık analizi |
| 🔍 **Fiyat Tahmini** | Marka / model / varyant + yıl / km / şehir / renk gir → LightGBM tahmini + %80 güven aralığı + özellik katkı grafiği |
| 📉 **Değer Kaybı** | Seçilen araç için yıl bazında medyan fiyat eğrisi; q25–q75 bant, toplam ve yıllık kayıp metrikleri |
| 💡 **Fırsat Dedektörü** | İlan fiyatını gir → benzer araçların dağılımına karşı fırsat skoru (Harika Fırsat → Pahalı) |
| 📊 **Piyasa Genel Bakış** | 250 bin ilanın marka / yakıt / yıl / şehir dağılımı; interaktif grafikler |
| 🏆 **En İyi Fırsatlar** | Piyasa ortancasından ≥%15 ucuz ilanlar; marka/indirim filtresi, hover tooltip detayları |
| ✨ **Karşılaştırma** | Birden fazla marka için yıl bazında fiyat eğrilerini yan yana karşılaştır |

Arayüz sade tutulur: "Piyasa Analizleri" altında varsayılan olarak yalnızca Fiyat Tahmini ve Genel Bakış görünür. Diğer dört analiz sekmesinin kodu duruyor; `app/panel.py` içinde `TUM_ANALIZLER = True` yapınca hepsi açılır.

Karar bölümü de varsayılan olarak sade açılır: 2. adımda yalnızca hazır öncelik profilleri, 3. adımda öneri ve 100 üzerinden uygunluk puanı, 4. adımda tek cümlelik sağlamlık sonucu görünür. İkili karşılaştırmalar, ağırlık yüzdeleri, duyarlılık tablosu ve yöntem adımları gizlidir; hesap aynıdır. Hepsini görmek için uygulamayı `OTOPULS_TAM=1 streamlit run app/panel.py` ile başlatın.

---

## Karar Desteği: AHP + TOPSIS

Uygulama iki bölümdür: "Hangi İlanı Almalıyım?" ve "Piyasa Analizleri". İlk bölüm çok ölçütlü karar verme yöntemiyle çalışır ve kullanıcıya tek bir ilan önerir. Ekranda her seferinde tek adım görünür, İleri ve Geri düğmeleriyle geçilir:

1. **Kısıtlar.** Bütçe, model yılı, en çok km, marka ve yakıt tipine uymayan ilanlar elenir. Kalan ilan sayısı 20.000'i aşarsa sabit tohumla 20.000 ilan örneklenir.
2. **Öncelikler (AHP).** Kullanıcı tek soruya cevap verir: hazır bir öncelik profili seçer (Dengeli, En ucuzu olsun, Az kullanılmış olsun, Kelepir olsun). Profil, dört ölçütün 6 ikili karşılaştırmasını (Saaty 1–9 ölçeği) doldurur; isteyen "Kendim ayarlayacağım" ile karşılaştırmaları elle yapar. İkili karşılaştırma matrisinin satırlarının geometrik ortalamasından ağırlıklar çıkar. Tutarlılık oranı (CR) hesaplanır, 0,10'u aşarsa kullanıcı uyarılır.
3. **Öneri (TOPSIS).** Karar matrisi vektör normuyla normalize edilir, ağırlıklarla çarpılır, her ilanın ideal ve negatif ideal çözüme uzaklığı bulunur. Yakınlık skoru en yüksek ilan önerilir, ilk 10 ilan tabloda gösterilir.
4. **Duyarlılık analizi.** Her ölçütün ağırlığı ±%10 ve ±%20 değiştirilip TOPSIS yeniden çalıştırılır (16 senaryo). Önerilen ilanın kaç senaryoda birinci kaldığı raporlanır.

| Ölçüt | Yön | Açıklama |
|---|---|---|
| Fiyat | Maliyet (düşük iyi) | İlan fiyatı |
| Km | Maliyet | Aracın kilometresi |
| Yaş | Maliyet | Referans yılı − model yılı |
| Adil fiyat farkı | Fayda (yüksek iyi) | (model tahmini − ilan fiyatı) / model tahmini |

Adil fiyat farkı, LightGBM modelinin tahmin ettiği piyasa değerine dayanır; fiyat tahmini modeli karar matrisinin bir sütununu besler.

İki koruma kuralı vardır. Fiyatı tahmini piyasa değerinin %25'inden fazla altında olan ilanlar şüpheli sayılıp elenir (muhtemel hatalı fiyat). Adil fiyat farkı %15'te doyar; bunun üstündeki fark ek puan getirmez, aksi halde TOPSIS her zaman en riskli ilanı öne çıkarır.

Kod `src/karar.py` içindedir (Streamlit'e bağımlı değildir), testleri `tests/test_karar.py` içindedir. Uygulamadaki "Yöntem adımları" bölümü ikili karşılaştırma matrisini, normalize ve ağırlıklı matrisleri, ideal çözümleri ve uzaklıkları adım adım gösterir.

Kaynaklar: Saaty, T. L. (1980). *The Analytic Hierarchy Process*. McGraw-Hill. · Hwang, C.-L., Yoon, K. (1981). *Multiple Attribute Decision Making: Methods and Applications*. Springer.

---

## Model Sonuçları

Test kümesi — 50.191 ilan (rastgele %20 ayrım):

| Model | R² | Ortanca hata |
|---|---:|---:|
| Taban (yalnızca yıl) | 0.549 | %24.5 |
| Ridge | 0.944 | %8.4 |
| Random Forest | 0.965 | %6.3 |
| **LightGBM** | **0.968** | **%5.9** |

---

## Veri

- **Kaynak:** Kaggle · *Turkey Used Cars Marketplace December 2025* · CC0
- **Kapsam:** Aralık 2025 kesiti · 250.955 temiz ilan (ham: 253.344)
- **Temizleme:** `src/temizle.py` — eksik değer, aykırı fiyat, km kırpma (300k), yakıt türü çıkarımı
- Ham veri repoda **yer almaz** — Kaggle'dan indir, `data/raw/arac_verisi.csv` olarak kaydet

---

## Yerel Kurulum

```bash
# 1. Ortam
python -m venv .venv_win          # Windows
.venv_win\Scripts\activate
pip install -r requirements.txt

# 2. Veriyi hazırla
python src/temizle.py             # data/processed/arac_temiz_v3.csv

# 3. Modeli eğit
# notebooks/05_modelleme.ipynb → models/ klasörü oluşur

# 4. Uygulamayı başlat
streamlit run app/panel.py        # http://localhost:8501

# 5. Testler (isteğe bağlı)
pytest
```

macOS/Linux: `python3.12 -m venv .venv` ve `source .venv/bin/activate`.

---

## Klasör Yapısı

```
app/         panel.py — Streamlit uygulaması (karar sihirbazı + 6 analiz sekmesi)
src/         temizle.py · ozellikler.py · karar.py (AHP, TOPSIS, duyarlılık)
models/      lgbm_model.txt · lgbm_meta.json · katalog.csv
data/        raw/ [git dışı] · processed/ · archive/ [git dışı]
notebooks/   01_ham_veri → 05_modelleme
tests/       test_ozellikler.py · test_karar.py · test_panel_smoke.py
reports/     veri_kaynagi.md · temizleme_kararlari.md · tez_plani.md
```

---

## Teknoloji

`Python 3.12` · `LightGBM 4.7` · `pandas 3.0` · `Streamlit 1.66` · `Altair` · `scikit-learn` · `Pillow`

---

## Sınırlılıklar

- Tek zaman kesiti (Aralık 2025) — canlı veri akışı yok
- Fiyatlar ilan fiyatıdır; gerçekleşen satışı yansıtmayabilir
- Hasar/boya geçmişi, vites tipi ve ilan tarihi modelde yer almıyor
- Yakıt tipi `variant` metninden türetilmiş; ~%26 ilanda belirlenemedi
- Kilometre 300.000'de kırpılmış
- Karar sekmesi dört ölçütle çalışır; hasar kaydı gibi veride olmayan ölçütler karara giremez
- Öneri ilan verisinin kesit tarihine aittir; ilanların hâlâ yayında olduğu anlamına gelmez

---

> **Not:** Bu proje eğitim amaçlıdır; yatırım tavsiyesi değildir.
