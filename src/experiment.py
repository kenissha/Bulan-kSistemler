"""
Ana deney: makalenin VIFD deneyinin (Tablo 6) yeniden üretimi.

Kurulum (makale Bölüm 3.3-3.4):
  - 5 farklı rastgele %80 eğitim / %20 test bölmesi (tabakalı), sonuçların ortalaması
  - 3 yöntem: Geleneksel ML, CBFC (FKM, c=4), CBFCN (FKMN, c=8)   [c değerleri makale Tablo 4]
  - Algoritmalar: LR, DT, RF, XGB, LGBM, CB  (makaledeki 10 algoritmanın en çok kullanılan 6'sı)
  - Hiperparametreler: makale Tablo 5'teki ortalama değerlere yakın SABİT değerler
    (basitleştirme: makale her bölmede ve her kümede ızgara araması yapıyor, biz yapmıyoruz)

Çalıştırma:  python src/experiment.py          (yaklaşık 10-15 dk)
Çıktılar  :  results/tables/*.csv
"""
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from cbfcn import CBFCNClassifier, ThresholdedClassifier
from data_prep import load_vifd
from fuzzy_clustering import FuzzyKMeans, FuzzyKMeansNoise, fuzzy_silhouette
from metrics import average_rank, evaluate

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "results" / "tables"

SEEDS = [0, 1, 2, 3, 4]          # 5 bölme
C_CBFC, C_CBFCN = 4, 8           # makale Tablo 4: FKM -> 4, FKMN -> 8 küme
ALPHA_CUT = 0.1                  # makalede sayı verilmemiş -> bizim seçimimiz


def base_models(seed):
    """Makale Tablo 5'e yakın sabit hiperparametreler."""
    return {
        "LR": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
        # rpart cp≈3e-3 × kök Gini (≈0.11) ≈ 3e-4 -> sklearn ccp_alpha karşılığı
        "DT": DecisionTreeClassifier(max_depth=15, min_samples_split=4, ccp_alpha=3e-4, random_state=seed),
        "RF": RandomForestClassifier(n_estimators=20, max_depth=6, max_features="sqrt", random_state=seed),
        "XGB": XGBClassifier(n_estimators=20, max_depth=6, learning_rate=0.3, gamma=1,
                             verbosity=0, random_state=seed),
        "LGBM": LGBMClassifier(n_estimators=20, max_depth=6, learning_rate=0.3, verbose=-1, random_state=seed),
        "CB": CatBoostClassifier(iterations=20, depth=3, verbose=0, random_seed=seed, thread_count=2,
                                 allow_writing_files=False),
    }


def make_variants(base, seed):
    return {
        "ML": ThresholdedClassifier(base),
        "CBFC": CBFCNClassifier(base, n_clusters=C_CBFC, noise=False, alpha_cut=ALPHA_CUT, random_state=seed),
        "CBFCN": CBFCNClassifier(base, n_clusters=C_CBFCN, noise=True, alpha_cut=ALPHA_CUT, random_state=seed),
    }


def run_main_experiment():
    X, y = load_vifd()
    rows = []
    for seed in SEEDS:
        Xtr, Xte, ytr, yte = train_test_split(X.values, y, test_size=0.2, stratify=y, random_state=seed)
        for algo, base in base_models(seed).items():
            for method, model in make_variants(base, seed).items():
                t0 = time.time()
                model.fit(Xtr, ytr)
                fit_s = time.time() - t0
                proba = model.predict_proba(Xte)[:, 1]
                name = algo if method == "ML" else f"{method}-{algo}"
                # (a) makaledeki gibi eğitimde optimize edilen eşik (Adım 7)
                rows.append({"seed": seed, "model": name, "method": method, "algo": algo,
                             "esik_turu": "optimize", "esik": model.threshold_, "sure_sn": fit_s,
                             **evaluate(yte, proba, (proba >= model.threshold_).astype(int))})
                # (b) varsayılan 0.5 eşiği (eşik seçiminin etkisini görmek için)
                rows.append({"seed": seed, "model": name, "method": method, "algo": algo,
                             "esik_turu": "0.5", "esik": 0.5, "sure_sn": fit_s,
                             **evaluate(yte, proba, (proba >= 0.5).astype(int))})
                print(f"seed={seed} {name:12s} AUC={rows[-1]['AUC']:.4f} H={rows[-1]['H']:.4f} "
                      f"({fit_s:.1f} sn)", flush=True)
    raw = pd.DataFrame(rows)
    raw.to_csv(TABLES / "tum_sonuclar_ham.csv", index=False)
    return raw


def summarize(raw):
    """5 bölmenin ortalaması + AvgR sıralaması (makale Tablo 6 formatı)."""
    metric_cols = ["Accuracy", "Brier", "H", "AUC", "Sensitivity", "Specificity", "Precision", "F1",
                   "esik", "sure_sn"]
    for esik_turu, sub in raw.groupby("esik_turu"):
        mean = sub.groupby(["model", "method", "algo"])[metric_cols].mean().reset_index()
        mean["AvgR"] = average_rank(mean.set_index("model")).values
        mean = mean.sort_values("AvgR")
        mean.to_csv(TABLES / f"ozet_esik_{esik_turu}.csv", index=False)

        # Yöntem bazında ortalama sıralar (makale Tablo 8 formatı)
        ranks = mean.set_index("model")[["Accuracy", "Brier", "H", "AUC", "Sensitivity", "Specificity"]].copy()
        for col in ranks:
            ranks[col] = ranks[col].rank(ascending=(col == "Brier"))
        ranks["method"] = mean.set_index("model")["method"]
        ranks.groupby("method").mean().to_csv(TABLES / f"yontem_siralari_esik_{esik_turu}.csv")


def run_silhouette_table():
    """Makale Tablo 4'ün yeniden üretimi: k = 3..10 için SIL.F (kümeleme z = (x, y), ölçeklemesiz)."""
    X, y = load_vifd()
    Z = np.column_stack([X.values, y]).astype(float)
    rows = []
    for name, cls in [("FKM", FuzzyKMeans), ("FKMN", FuzzyKMeansNoise)]:
        for k in range(3, 11):
            model = cls(n_clusters=k, m=2.0, n_init=3, random_state=1).fit(Z)
            rows.append({"algoritma": name, "k": k,
                         "SIL.F": fuzzy_silhouette(Z, model.u_[:, :k], sample_size=4000)})
            print(f"SIL.F {name} k={k}: {rows[-1]['SIL.F']:.4f}", flush=True)
    pd.DataFrame(rows).to_csv(TABLES / "silf_bizim.csv", index=False)


if __name__ == "__main__":
    TABLES.mkdir(parents=True, exist_ok=True)
    run_silhouette_table()
    summarize(run_main_experiment())
    print("Bitti ->", TABLES)
