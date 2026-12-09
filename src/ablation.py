"""
Ablasyon (duyarlılık) deneyi — KENDİ EKLEMEMİZ.
Soru: CBFCN neden geleneksel ML'yi geçemedi? Hangi ayar ne kadar etkiliyor?

Sabit tutulanlar: LR ve XGB temel modelleri, 3 bölme (seed 0-2), %80/%20.
Değiştirilenler:
  - gürültü kümesinin tek başına etkisi: CBFC c=4  vs  CBFCN c=4
  - küme sayısı: CBFCN c=4  vs  c=8 (makale)
  - α-kesim: 0 / 0.1 / 0.25
  - gürültü uzaklığı δ: ortalama uzaklık (fclust varsayılanı) / ×0.5 / ×0.25
  - kümeleme öncesi standartlaştırma: yok (makale) / var

Çalıştırma:  python src/ablation.py   ->  results/tables/ablasyon.csv
"""
import warnings
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from cbfcn import CBFCNClassifier, ThresholdedClassifier
from data_prep import load_vifd
from experiment import base_models
from metrics import evaluate

warnings.filterwarnings("ignore")
TABLES = Path(__file__).resolve().parents[1] / "results" / "tables"

CONFIGS = {
    "ML (bulanık yok)":          None,
    "CBFC c=4, α=0.1":           dict(n_clusters=4, noise=False, alpha_cut=0.1),
    "CBFCN c=4, α=0.1":          dict(n_clusters=4, noise=True, alpha_cut=0.1),
    "CBFCN c=8, α=0.1 (ana)":    dict(n_clusters=8, noise=True, alpha_cut=0.1),
    "CBFCN c=8, α=0":            dict(n_clusters=8, noise=True, alpha_cut=0.0),
    "CBFCN c=8, α=0.25":         dict(n_clusters=8, noise=True, alpha_cut=0.25),
    "CBFCN c=8, δ×0.5":          dict(n_clusters=8, noise=True, alpha_cut=0.1, delta_scale=0.5),
    "CBFCN c=8, δ×0.25":         dict(n_clusters=8, noise=True, alpha_cut=0.1, delta_scale=0.25),
    "CBFCN c=8, standart":       dict(n_clusters=8, noise=True, alpha_cut=0.1, standardize=True),
}

if __name__ == "__main__":
    X, y = load_vifd()
    rows = []
    for seed in [0, 1, 2]:
        Xtr, Xte, ytr, yte = train_test_split(X.values, y, test_size=0.2, stratify=y, random_state=seed)
        bases = base_models(seed)
        for algo in ["LR", "XGB"]:
            for name, cfg in CONFIGS.items():
                model = ThresholdedClassifier(bases[algo]) if cfg is None else \
                    CBFCNClassifier(bases[algo], random_state=seed, **cfg)
                model.fit(Xtr, ytr)
                proba = model.predict_proba(Xte)[:, 1]
                r = evaluate(yte, proba, model.predict(Xte))
                noise_mu = model.membership(Xte)[:, -1].mean() if cfg and cfg.get("noise") else float("nan")
                rows.append({"seed": seed, "algo": algo, "ayar": name, "ort_gurultu_uyeligi": noise_mu, **r})
                print(f"seed={seed} {algo:4s} {name:24s} AUC={r['AUC']:.4f} H={r['H']:.4f}", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(TABLES / "ablasyon_ham.csv", index=False)
    summary = df.groupby(["algo", "ayar"], sort=False)[["AUC", "H", "Brier", "Sensitivity", "Specificity", "F1", "ort_gurultu_uyeligi"]].mean()
    summary.to_csv(TABLES / "ablasyon.csv")
    print(summary.round(4))
