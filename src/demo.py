"""
Sınıf içi canlı demo (yaklaşık 1-2 dakika).

    python src/demo.py

Tek bir eğitim/test bölmesinde (seed = 0):
  1) Veri setinin makaleyle aynı olduğunu gösterir (15.100 kayıt / 892 dolandırıcılık).
  2) LR ve XGB için Geleneksel / CBFC / CBFCN modellerini eğitir, makale Tablo 6 ile yan yana koyar.
  3) CBFCN'nin KURAL TABANINI gösterir: her küme bir "EĞER ... O HALDE ..." kuralı.
  4) Eşitlik 13'ü elle hesaplayıp predict_proba ile karşılaştırır.
  5) Mamdani triyajın 3 × 3 kural tabanını, bir dosya için adım adım çıkarımı ve sonuçları gösterir.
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
from kural_tabani import cbfcn_kural_tabani
from metrics import evaluate
from models import base_models

warnings.filterwarnings("ignore")
pd.set_option("display.width", 160)
pd.set_option("display.max_colwidth", 70)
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

    baslik("3) CBFCN-XGB KURAL TABANI: her küme bir bulanık kural (Sugeno tipi)")
    m = fitted["CBFCN-XGB"]
    U = m.membership(Xtr)
    print(f"Kural sayısı: {len(m.models_)} (8 gerçek küme + 1 gürültü kümesi),  δ = {m.delta_:.2f}")
    print("Kural k: EĞER dosya K_k'ya μ_k derecesinde aitse O HALDE P = f_k(x, μ_k);  çıkış = Σ μ_k P_k / Σ μ_k\n")
    kt = cbfcn_kural_tabani(m, Xtr, ytr, X.columns)
    print(kt.drop(columns=["O HALDE (sonuç)"]).to_string(index=False))
    print(f"\nGürültü üyeliği > 0,01 olan dosya oranı: %{100 * (U[:, -1] > 0.01).mean():.1f}  (gürültü kümesi neredeyse boş)")

    baslik("4) EŞİTLİK 13'ÜN ELLE DOĞRULANMASI (ilk 3 test dosyası)")
    P, Ut = m.local_probas(Xte[:3])
    elle = (P * Ut).sum(1) / Ut.sum(1)
    print("Elle  Σ P_k·μ_k / Σ μ_k :", elle.round(4))
    print("predict_proba         :", m.predict_proba(Xte[:3])[:, 1].round(4))

    baslik("5) MAMDANİ TRİYAJ (kendi eklememiz): 3 × 3 = 9 kural, min-max çıkarım, COA")
    oran = mt.kume_oranlari(U, ytr)                       # her kümenin geçmiş dolandırıcılık oranı r_k
    skor = m.predict_proba(Xte)[:, 1]
    risk = mt.kume_riski(m.membership(Xte), oran)          # Σ μ_k r_k
    tr = {"dusuk": "düşük", "orta": "orta", "yuksek": "yüksek"}
    print("Kural tabanı (satır = skor, sütun = küme riski):")
    tablo = pd.DataFrame(index=[f"skor {tr[t]}" for t in tr], columns=[f"risk {tr[t]}" for t in tr])
    for k, (a_, b_, c_) in enumerate(mt.KURALLAR):
        tablo.loc[f"skor {tr[a_]}", f"risk {tr[b_]}"] = f"K{k + 1}: {c_}"
    print(tablo.to_string())

    i = int(np.argmax((skor > 0.12) & (skor < 0.25) & (risk > 0.06)))     # örnek: ara bölgede bir dosya
    print(f"\nÖrnek dosya #{i}: skor = {skor[i]:.3f}, küme riski = {risk[i]:.3f}, gerçek etiket = {yte[i]}")
    mu_s, mu_r = mt.bulaniklastir(skor[i], risk[i])
    print("  1) Bulanıklaştırma  skor:", {tr[k]: round(v, 2) for k, v in mu_s.items()},
          " risk:", {tr[k]: round(v, 2) for k, v in mu_r.items()})
    puan, ates, _ = mt.infer(skor[i], risk[i], return_details=True)
    aktif = [f"K{j + 1}={w:.2f}" for j, w in enumerate(ates) if w > 0]
    print("  2) Ateşlenen kurallar (VE = min):", ", ".join(aktif))
    print(f"  3) Kırpma (min) + birleşim (max) + alan merkezi (COA) -> öncelik = {puan:.1f} -> {mt.priority_label(puan)}")

    F = mt.ateslenme_matrisi(skor, risk)
    print("\nHer kuralın ateşlendiği test dosyası sayısı:",
          ", ".join(f"K{j + 1}={n}" for j, n in enumerate((F > 0).sum(0))))
    karar = np.array([mt.priority_label(p) for p in mt.infer_many(skor, risk)])
    ozet = pd.DataFrame({"karar": karar, "gerçek": yte}).groupby("karar")["gerçek"].agg(["count", "mean"])
    ozet.columns = ["dosya sayısı", "gerçek dolandırıcılık oranı"]
    print(ozet.round(3).to_string())

    print(f"\nToplam süre: {time.time() - t0:.0f} sn")


if __name__ == "__main__":
    main()
