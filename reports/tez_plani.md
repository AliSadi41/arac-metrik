# Türkiye İkinci El Otomobil Piyasasında Fiyat Tahmini ve Çok Ölçütlü İlan Önerisi — Rapor Planı

## 1. Giriş
- Problem nedir? Alıcı ve satıcı adil fiyatı bilmiyor; piyasada bilgi asimetrisi var.
- Neden önemli? Enflasyonist ortamda doğru fiyatlama ihtiyacı.
- Karar problemi: bütçesi ve öncelikleri belli bir alıcı, binlerce ilan arasından hangisini seçmeli?

## 2. Literatür
- (Doldurulacak: ikinci el araç fiyat tahmini üzerine 3–5 çalışma. Örnek: arabam.com verisiyle regresyon ve ağaç tabanlı modelleri karşılaştıran yüksek lisans tezi, MEF Üniversitesi, 2018.)

## 3. Veri
- **Kaynak:** Kaggle, *Turkey Used Cars Marketplace December 2025* (Eyup Yilmaz); sahibinden.com'dan otomatik toplanmış, Aralık 2025 kesiti, 253.344 ilan, CC0 etiketli. Ayrıntı: `veri_kaynagi.md`.
- **Temizleme:** `src/temizle.py` boru hattı; 250.955 ilan kaldı. Karar günlüğü: `temizleme_kararlari.md`.
- **Sınırlılıklar:**
  - Fiyat, gerçekleşen satış fiyatı değil ilan fiyatıdır.
  - Tek zaman kesiti (Aralık 2025); model bu dönemi temsil eder.
  - İkincil veri; hasar/boya, vites ve ilan tarihi bilgisi yok.
  - `km` değeri 300.000'de kırpılmış (bayrakla işaretlendi).
  - Yakıt tipi `variant` metninden türetildi; ilanların yaklaşık %26'sında belirlenemedi.
  - 1995 öncesi araçlar ve fiyatı 10 milyon TL ve üstü ilanlar kapsam dışı.

## 4. Yöntem
- Veri temizleme ve özellik türetme (`src/temizle.py`)
- Keşifsel veri analizi (EDA)
- Modelleme: taban çizgisi (yalnızca model yılı), Linear Regression, Random Forest, XGBoost/LightGBM; hedef `log_price`
- Yorumlama: SHAP
- Ölçüm: MAE, RMSE, R² (log ve TL cinsinden)
- Çok ölçütlü karar verme (`src/karar.py`):
  - Ölçütler: Fiyat, Km, Yaş, Hasar (maliyet) ve Adil fiyat farkı (fayda). Adil fiyat farkı = (model tahmini − ilan fiyatı) / model tahmini. Hasar: sentetik ekspertizden 0–1 puan (`src/hasar.py`).
  - AHP (Saaty, 1980): 10 ikili karşılaştırma, satır geometrik ortalamasıyla ağırlık, tutarlılık oranı (CR ≤ 0,10).
  - TOPSIS (Hwang ve Yoon, 1981): vektör normalizasyonu, ideal ve negatif ideal çözüme uzaklık, yakınlık skoru.
  - Koruma kuralları: piyasa değerinin %25'inden fazla altındaki ilanlar elenir; adil fiyat farkı %15'te doyar.
  - Duyarlılık analizi: her ölçütün ağırlığı ±%10 ve ±%20 değiştirilir (20 senaryo), birinci ilanın değişip değişmediğine bakılır.

## 5. Bulgular
Test kümesi 50.191 ilan (rastgele %20 ayrım). Kaynak: `model_sonuclari.csv`.

| Model | R² (log) | MAE (TL) | Ortanca hata |
|---|---:|---:|---:|
| Taban (yalnızca yıl) | 0,549 | 385.386 | %24,5 |
| Doğrusal (Ridge) | 0,944 | 121.870 | %8,4 |
| Random Forest | 0,965 | 83.750 | %6,3 |
| LightGBM | 0,968 | 79.578 | %5,9 |

- LightGBM en düşük hatayı verdi ve uygulamada kullanılıyor.
- Karar sekmesi, varsayılan ayarlarla (bütçe 1.000.000 TL, 2016–2025, en çok 150.000 km, eşit ağırlık) 18.584 aday arasından öneri yapıyor; 229 ilan şüpheli eşiğine takılıp eleniyor. Bu senaryoda önerilen ilan 16 duyarlılık senaryosunun 13'ünde birinci kalıyor.
- (Doldurulacak: özellik önemleri ve SHAP bulguları, şehir etkisi, değer kaybı profilleri.)

## 6. Uygulama
- Streamlit ile iki bölümlü web uygulaması (`app/panel.py`): karar sihirbazı ve altı analiz sekmesi.
- "Hangi İlanı Almalıyım?" bölümü dört adımlıdır, ekranda tek adım görünür: kısıtlar, AHP karşılaştırmaları, TOPSIS önerisi ve "neden bu ilan" açıklaması, duyarlılık analizi ve yöntemin ara tabloları.
- Piyasa Analizleri: fiyat tahmini, değer kaybı, fırsat dedektörü, piyasa genel bakış, en iyi fırsatlar, marka karşılaştırma.
- Testler: `tests/` altında 75 test (özellikler, karar modülü, panel).

## 7. Sonuç
- (Doldurulacak.)

## Araştırma soruları
1. Hangi özellikler (yaş, km, marka, model, şehir, renk, yakıt) ikinci el otomobil fiyatını en çok etkiliyor?
2. Hangi makine öğrenmesi modeli fiyatı en düşük hatayla tahmin ediyor?
3. Marka ve model bazında yaş–fiyat (değer kaybı) profili nasıl değişiyor?
4. Şehir, diğer özellikler sabitken fiyatı anlamlı biçimde etkiliyor mu?
5. Alıcının öncelikleri (fiyat, km, yaş, adil fiyat farkı) değiştiğinde önerilen ilan nasıl değişiyor; öneri ağırlıklardaki küçük değişikliklere karşı sağlam mı?

## Kaynaklar
- Saaty, T. L. (1980). *The Analytic Hierarchy Process*. McGraw-Hill.
- Hwang, C.-L., Yoon, K. (1981). *Multiple Attribute Decision Making: Methods and Applications*. Springer.
- (Doldurulacak: ikinci el araç fiyat tahmini çalışmaları, bkz. Bölüm 2.)
