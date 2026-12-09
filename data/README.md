# Veri

## fraud_oracle.csv — VIFD (Vehicle Insurance Fraud Detection)

- **Kaynak:** Angoss KnowledgeSeeker araç sigortası hasar verisi. Makalenin verdiği bağlantı:
  https://www.kaggle.com/datasets/khusheekapoor/vehicle-insurance-fraud-detection
  (aynı veri Kaggle'da `fraud_oracle.csv` / `carclaims.csv` adlarıyla da yayımlanır).
- **Ham hali:** 15.420 kayıt, 33 sütun, hedef `FraudFound_P` (923 dolandırıcılık).
- **Temizlik sonrası (src/data_prep.py):** `Age = 0` olan 320 kayıt atılır → **15.100 kayıt, 892 dolandırıcılık (%5,90)**.
  Bu sayılar makalenin Tablo 3'üyle birebir aynıdır.

## makale/

Makaleden elle aktarılan tablolar (karşılaştırma için):

| Dosya | İçerik |
|---|---|
| `tablo4_silf.csv` | Tablo 4: k = 3..10 için SIL.F değerleri (FKM ve FKMN, VIFD ve HPFD) |
| `tablo6_vifd.csv` | Tablo 6: VIFD'de 33 modelin 6 metriği ve ortalama sırası (AvgR) |
