"""
Bir kuralın nerede tanımlı olduğunu, ne zaman tetiklendiğini ve bir dosyada nasıl çalıştığını gösterir.

    python src/kural_goster.py 8        # 8. kural (1-9 arası bir sayı ver)

İki kural tabanı için de gösterir:
  A) Mamdani triyaj kuralı K_n   (src/mamdani_triage.py, KURALLAR listesi)
  B) CBFCN kuralı K_n            (her küme bir kural; n = 9 ise gürültü kümesi)
"""
import sys
import warnings

import numpy as np
from sklearn.model_selection import train_test_split

import mamdani_triage as mt
from cbfcn import CBFCNClassifier
from data_prep import load_vifd
from kural_tabani import cbfcn_kural_tabani
from models import base_models

warnings.filterwarnings("ignore")
TR = {"dusuk": "düşük", "orta": "orta", "yuksek": "yüksek", "rutin": "rutin",
      "ek_belge": "ek belge", "uzman_incelemesi": "uzman incelemesi"}


def main(n):
    k = n - 1
    X, y = load_vifd()
    Xtr, Xte, ytr, yte = train_test_split(X.values, y, test_size=0.2, stratify=y, random_state=0)
    print("Model eğitiliyor (CBFCN-XGB, seed = 0) ...", flush=True)
    m = CBFCNClassifier(base_models(0)["XGB"], n_clusters=8, noise=True, random_state=0).fit(Xtr, ytr)

    # ------------------------------------------------------------------ A) Mamdani kuralı
    s_t, r_t, o_t = mt.KURALLAR[k]
    print("\n" + "=" * 78)
    print(f"A) MAMDANİ KURAL K{n}:  EĞER skor {TR[s_t]} VE küme riski {TR[r_t]} İSE {TR[o_t]}")
    print("=" * 78)
    print(f"Tanım      : src/mamdani_triage.py satır {62 + n}  (KURALLAR listesinin {n}. elemanı)")
    print("Çalıştığı  : src/mamdani_triage.py satır 97-101 (infer içindeki döngü)")
    print(f"             98: w = min(μ_skor[{s_t}], μ_risk[{r_t}])   -> VE = min, ateşleme derecesi")
    print(f"            100: {TR[o_t]} kümesi w seviyesinde kırpılır  (min)")
    print("            101: diğer kuralların çıktılarıyla birleştirilir  (max)")
    grid = np.linspace(0, 1, 10001)
    s_rng = grid[mt.SKOR_TERIMLERI[s_t](grid) > 0]
    r_rng = grid[mt.RISK_TERIMLERI[r_t](grid) > 0]
    print(f"Ne zaman tetiklenir: skor {s_rng.min():.3f}–{s_rng.max():.3f} aralığında VE "
          f"risk {r_rng.min():.3f}–{r_rng.max():.3f} aralığında olduğunda (iki üyelik de > 0)")

    oran = mt.kume_oranlari(m.membership(Xtr), ytr)
    skor = m.predict_proba(Xte)[:, 1]
    risk = mt.kume_riski(m.membership(Xte), oran)
    F = mt.ateslenme_matrisi(skor, risk)
    print(f"Test setinde tetiklendiği dosya sayısı: {(F[:, k] > 0).sum()} / {len(yte)}")

    i = int(np.argmax(F[:, k]))
    mu_s, mu_r = mt.bulaniklastir(skor[i], risk[i])
    puan = mt.infer(skor[i], risk[i])
    print(f"\nÖrnek dosya #{i} (K{n}'in en güçlü tetiklendiği dosya): skor = {skor[i]:.3f}, risk = {risk[i]:.3f}, "
          f"gerçek etiket = {yte[i]}")
    print(f"  1) Bulanıklaştırma : μ_skor[{TR[s_t]}] = {mu_s[s_t]:.2f},  μ_risk[{TR[r_t]}] = {mu_r[r_t]:.2f}")
    print(f"  2) K{n} ateşleme    : min({mu_s[s_t]:.2f}; {mu_r[r_t]:.2f}) = {F[i, k]:.2f}")
    aktif = ", ".join(f"K{j + 1}={w:.2f}" for j, w in enumerate(F[i]) if w > 0)
    print(f"     Bu dosyada tetiklenen tüm kurallar: {aktif}")
    print(f"  3) Kırpma + max + COA -> öncelik = {puan:.1f} -> {TR[mt.priority_label(puan)]}")

    # ------------------------------------------------------------------ B) CBFCN kuralı
    kt = cbfcn_kural_tabani(m, Xtr, ytr, X.columns).iloc[k]
    print("\n" + "=" * 78)
    print(f"B) CBFCN KURAL {kt['Kural']}:  EĞER {kt['EĞER (öncül)']}  O HALDE P = f_{kt['Kural']}(x, μ)")
    print("=" * 78)
    print(f"Ağırlık ≈ {kt['Ağırlık (≈dosya)']} dosya, kümedeki dolandırıcılık %{kt['Dolandırıcılık %']}, "
          f"alt örneklem {kt['Alt örneklem']}, α = {kt['α']}")
    print("Tanım / eğitim : src/cbfcn.py satır 126-136 (k = %d): μ > α olan dosyalarla kuralın modeli eğitilir" % k)
    print("Tetiklenme     : src/cbfcn.py satır 89-95: dosyanın bu kümeye üyeliği μ (ateşleme derecesi)")
    print("Çıkış          : src/cbfcn.py satır 147 (kuralın olasılığı P), satır 153 (Eş. 13 ağırlıklı ortalama)")
    P, U = m.local_probas(Xte)
    j = int(np.argmax(U[:, k]))
    katki = P[j, k] * U[j, k] / U[j].sum()
    print(f"\nÖrnek dosya #{j} (bu kurala en çok ait olan): μ = {U[j, k]:.2f}, kuralın olasılığı P = {P[j, k]:.3f}, "
          f"Eş. 13'e katkısı = {katki:.3f}, toplam sonuç = {(P[j] * U[j]).sum() / U[j].sum():.3f}")


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    if not 1 <= n <= 9:
        sys.exit("Kural numarası 1-9 arası olmalı.")
    main(n)
