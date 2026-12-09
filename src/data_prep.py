"""
VIFD (Vehicle Insurance Fraud Detection) veri setinin makaledeki gibi hazırlanması.

Kaynak: Angoss KnowledgeSeeker araç sigortası hasar verisi (Kaggle: "vehicle-insurance-fraud-detection",
dosya adı fraud_oracle.csv / carclaims.csv). Makale (Koç vd., 2024) Bölüm 3.1 ve Tablo 1-3.

Makaleyle birebir eşleşen adımlar
---------------------------------
- Ham veri: 15.420 kayıt, 923 dolandırıcılık.
- Age = 0 olan 320 kayıt eksik/hatalı kabul edilip atılır -> 15.100 kayıt, 892 dolandırıcılık (%5,90).
  (Makale Tablo 3: "15100, [14208/892], 5.90" -> sayılar birebir tutuyor.)
- Kullanılan değişkenler Tablo 1'deki 42 özelliktir (Fisher skoru + RFE ile makalede seçilmiş).
  Biz seçimi tekrar yapmıyoruz, makalenin seçtiği listeyi doğrudan kullanıyoruz.

Bizim kararlarımız (makalede açıkça yazmayanlar)
------------------------------------------------
- Tablo 1'de "Continuous" denen aralık değişkenleri ("more than 30", "3 to 4" ...) sıralı sayılara çevrildi.
- AddressChange_Claim tabloda "Categorical" ama tek sütun; 5 seviyeli sıralı olduğu için sıralı kodlandı.
- İkili değişkenler (Sex, Fault, ...) 0/1 yapıldı; çok seviyeli olanlar Tablo 1'deki kukla (dummy) sütunlara açıldı.
"""
from pathlib import Path

import numpy as np
import pandas as pd

DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "fraud_oracle.csv"
TARGET = "FraudFound_P"

# Aralık şeklinde yazılmış sıralı değişkenler -> sayı
ORDINAL_MAPS = {
    "VehiclePrice": {"less than 20000": 1, "20000 to 29000": 2, "30000 to 39000": 3,
                     "40000 to 59000": 4, "60000 to 69000": 5, "more than 69000": 6},
    "Days_Policy_Accident": {"none": 0, "1 to 7": 1, "8 to 15": 2, "15 to 30": 3, "more than 30": 4},
    "PastNumberOfClaims": {"none": 0, "1": 1, "2 to 4": 2, "more than 4": 3},
    "AgeOfVehicle": {"new": 0, "2 years": 2, "3 years": 3, "4 years": 4, "5 years": 5,
                     "6 years": 6, "7 years": 7, "more than 7": 8},
    "NumberOfSuppliments": {"none": 0, "1 to 2": 1, "3 to 5": 2, "more than 5": 3},
    "AddressChange_Claim": {"no change": 0, "under 6 months": 1, "1 year": 2,
                            "2 to 3 years": 3, "4 to 8 years": 4},
    "NumberOfCars": {"1 vehicle": 1, "2 vehicles": 2, "3 to 4": 3, "5 to 8": 4, "more than 8": 5},
}

# İkili değişkenler: hangi değer 1 kodlanacak
BINARY_MAPS = {
    "AccidentArea": "Urban",
    "Sex": "Male",
    "Fault": "Policy Holder",
    "PoliceReportFiled": "Yes",
    "WitnessPresent": "Yes",
    "AgentType": "External",
}

# Tablo 1'deki kukla (dummy) sütunlar: değişken -> makalede listelenen seviyeler
DUMMY_LEVELS = {
    "DayOfWeekClaimed": ["Monday", "Saturday", "Sunday", "Thursday", "Tuesday", "Wednesday"],
    "MonthClaimed": ["Aug", "Dec", "Feb", "Jan", "Jul", "Jun", "Mar", "May", "Nov", "Oct", "Sep"],
    "WeekOfMonthClaimed": [2, 3, 4, 5],
    "VehicleCategory": ["Sport", "Utility"],
    "Year": [1995, 1996],
    "BasePolicy": ["Collision", "Liability"],
}

CONTINUOUS = ["Age", "Deductible"]


def load_vifd(path=DATA_PATH):
    """Makaledeki VIFD veri setini döndürür: X (15100 × 42 sayısal DataFrame), y (0/1 dizisi)."""
    raw = pd.read_csv(path)
    raw = raw[raw["Age"] != 0].reset_index(drop=True)   # 320 hatalı kayıt atılır

    X = pd.DataFrame(index=raw.index)
    for col, levels in DUMMY_LEVELS.items():
        for level in levels:
            X[f"{col}_{level}"] = (raw[col] == level).astype(float)
    for col, one_value in BINARY_MAPS.items():
        X[col] = (raw[col] == one_value).astype(float)
    for col in CONTINUOUS:
        X[col] = raw[col].astype(float)
    for col, mapping in ORDINAL_MAPS.items():
        X[col] = raw[col].map(mapping).astype(float)

    y = raw[TARGET].astype(int).to_numpy()
    assert X.notna().all().all(), "Eşlenmeyen kategori kaldı"
    return X, y
