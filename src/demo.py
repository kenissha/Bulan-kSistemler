"""
Sınıf içi canlı demo (yaklaşık 1-2 dakika).

    python src/demo.py

Tek bir eğitim/test bölmesinde (seed = 0):
  1) Veri setinin makaleyle aynı olduğunu gösterir (15.100 kayıt / 892 dolandırıcılık).
  2) LR ve XGB için Geleneksel / CBFC / CBFCN modellerini eğitir, makale Tablo 6 ile yan yana koyar.
  3) CBFCN'nin içini açar: kural (küme) sayısı, δ, alt örneklemler, kümelerdeki dolandırıcılık oranı.
  4) Eşitlik 13'ü elle hesaplayıp predict_proba ile karşılaştırır.
  5) Mamdani triyajı birkaç test dosyasında çalıştırır.
"""
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

import mamdani_triage as mt
from cbfcn import CBFCNClassifier, ThresholdedClassifier
from data_prep import load_vifd
from metrics import evaluate
from models import base_models

warnings.filterwarnings("ignore")
pd.set_option("display.width", 120)
ROOT = Path(__file__).resolve().parents[1]


def baslik(metin):
    print("\n" + "=" * 78 + f"\n{metin}\n" + "=" * 78)


def main():
    t0 = time.time()

    baslik("1) VERİ: makale Tablo 3 -> 15100 kayıt, 892 dolandırıcılık (%5,90)")
    X, y = load_vifd()
    print(f"Bizim veri : {X.shape[0]} kayıt, {X.shape[1]} değişken, {y.sum()} dolandırıcılık (%{100 * y.mean():.2f})")

    Xtr, Xte, ytr, yte = train_test_split(X.values, y, test_size=0.2, stratify=y, random_state=0)
    print(f"Eğitim/test: {len(ytr)} / {len(yte)} (tabakalı %80/%20, seed=0)")

    baslik("2) MODELLER: bizim sonuç (tek bölme) ve makale Tablo 6 (5 bölme ortalaması)")
    paper = pd.read_csv(ROOT / "data" / "makale" / "tablo6_vifd.csv").set_index("model")
    bases = base_models(0)
    rows, fitted = [], {}
    for algo in ["LR", "XGB"]:
        for method, model in [("ML", ThresholdedClassifier(bases[algo])),
                              ("CBFC", CBFCNClassifier(bases[algo], n_clusters=4, noise=False, random_state=0)),
                              ("CBFCN", CBFCNClassifier(bases[algo], n_clusters=8, noise=True, random_state=0))]:
            name = algo if method == "ML" else f"{method}-{algo}"
            model.fit(Xtr, ytr)
            proba = model.predict_proba(Xte)[:, 1]
            r = evaluate(yte, proba, model.predict(Xte))
            rows.append({"model": name, "AUC": r["AUC"], "AUC (makale)": paper.loc[name, "AUC"],
                         "H": r["H"], "H (makale)": paper.loc[name, "H"],
                         "Duyarlılık": r["Sensitivity"], "Özgüllük": r["Specificity"], "eşik": model.threshold_})
            fitted[name] = model
            print(f"  eğitildi: {name:10s} ({time.time() - t0:4.0f} sn)", flush=True)
    print(pd.DataFrame(rows).set_index("model").round(3).to_string())

    baslik("3) CBFCN-XGB İÇİNDEN BAKIŞ")
    m = fitted["CBFCN-XGB"]
    U = m.membership(Xtr)
    print(f"Kural (küme) sayısı : {len(m.models_)}  (8 gerçek küme + 1 gürültü kümesi)")
    print(f"Gürültü uzaklığı δ  : {m.delta_:.2f}")
    rate = (U * ytr[:, None]).sum(0) / U.sum(0)
    info = pd.DataFrame({"üyelik toplamı (≈dosya)": U.sum(0).round(0), "dolandırıcılık oranı %": (100 * rate).round(1),
                         "alt örneklem": m.subset_sizes_, "kullanılan α": m.used_alpha_},
                        index=[f"K{k + 1}" for k in range(8)] + ["Gürültü"])
    print(info.to_string())
    print(f"Gürültü üyeliği > 0,01 olan dosya oranı: %{100 * (U[:, -1] > 0.01).mean():.1f}")

    baslik("4) EŞİTLİK 13'ÜN ELLE DOĞRULANMASI (ilk 3 test dosyası)")
    P, Ut = m.local_probas(Xte[:3])
    elle = (P * Ut).sum(1) / Ut.sum(1)
    print("Elle  Σ P_k·μ_k / Σ μ_k :", elle.round(4))
    print("predict_proba         :", m.predict_proba(Xte[:3])[:, 1].round(4))

    baslik("5) MAMDANİ TRİYAJ (kendi eklememiz)")
    skor = m.predict_proba(Xte)[:, 1]
    gur = m.membership(Xte)[:, -1]
    puan = mt.infer_many(skor, gur)
    karar = np.array([mt.priority_label(p) for p in puan])
    ozet = pd.DataFrame({"karar": karar, "gerçek": yte}).groupby("karar")["gerçek"].agg(["count", "mean"])
    ozet.columns = ["dosya sayısı", "gerçek dolandırıcılık oranı"]
    print(ozet.round(3).to_string())

    print(f"\nToplam süre: {time.time() - t0:.0f} sn")


if __name__ == "__main__":
    main()
