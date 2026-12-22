"""
Kural tabanlarını ve kuralların kodda nerede kullanıldığını gösterir.

    python src/kural_goster.py nerede   # kuralların kodda geçtiği tüm satırlar (model eğitmez, anında)
    python src/kural_goster.py hepsi    # 9 Mamdani + 9 CBFCN kuralı, tetiklenme sayıları ve satırlar
    python src/kural_goster.py 8        # tek bir kural (1-9): tanımı, tetiklenmesi, örnek hesap

İki kural tabanı vardır:
  A) Mamdani triyaj kuralları K1-K9  (src/mamdani_triage.py, KURALLAR listesi)
  B) CBFCN kuralları K1-K8 + Gürültü (her küme bir kural, src/cbfcn.py)

Satır numaraları elle yazılmaz; kaynak dosyalarda aranarak bulunur (kod değişse de doğru kalır).
"""
import re
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
SRC = Path(__file__).resolve().parent
TR = {"dusuk": "düşük", "orta": "orta", "yuksek": "yüksek", "rutin": "rutin",
      "ek_belge": "ek belge", "uzman_incelemesi": "uzman incelemesi"}

# (başlık, dosya, aranan ifade); dosya "*" ise grubun kendi dosyaları dışındaki tüm src/*.py dosyaları
ARAMA = {
    "A) MAMDANİ KURAL TABANI": [
        ("Kuralların tanımı (9 kural)", "mamdani_triage.py", r"^KURALLAR = \[|# K\d"),
        ("Dilsel terimler (üyelik fonksiyonları)", "mamdani_triage.py", r"^(SKOR|RISK|ONCELIK)_TERIMLERI = "),
        ("Bulanıklaştırma", "mamdani_triage.py", r"mu_s, mu_r = bulaniklastir"),
        ("Kuralların tek tek gezildiği döngü", "mamdani_triage.py", r"for s_term, r_term, out_term in KURALLAR"),
        ("Ateşleme: VE = min", "mamdani_triage.py", r"w = min\("),
        ("Kırpma (min)", "mamdani_triage.py", r"clipped = np\.minimum"),
        ("Kuralların birleşimi (max)", "mamdani_triage.py", r"aggregated = np\.maximum"),
        ("Berraklaştırma (COA)", "mamdani_triage.py", r"score = float\("),
        ("Kuralları kullanan diğer dosyalar", "*", r"mt\.KURALLAR|ateslenme_matrisi\(|infer_many\(|mt\.infer\("),
    ],
    "B) CBFCN KURAL TABANI": [
        ("Kümeleme -> kuralların öncülleri (merkezler)", "cbfcn.py", r"Clusterer = |self\.centers_x_ = "),
        ("Kural sayısı (c küme + 1 gürültü)", "cbfcn.py", r"n_rules = U\.shape"),
        ("Ateşleme derecesi = üyelik μ (gürültü kuralı = δ sütunu)", "cbfcn.py",
         r"def membership\(|self\.delta_ \*\* 2|return memberships_from_distances"),
        ("Her kuralın modelinin eğitildiği döngü", "cbfcn.py",
         r"for k in range\(n_rules\)|idx = np\.where\(U\[:, k\] > alpha\)|model = clone"),
        ("Her kuralın çıktısı P_k", "cbfcn.py", r"P = np\.column_stack"),
        ("Kuralların birleşimi (Eş. 13)", "cbfcn.py", r"proba = \(P \* U\)"),
        ("Okunur kural tablosu", "kural_tabani.py", r"def cbfcn_kural_tabani|oncul = "),
        ("Kuralları kullanan diğer dosyalar", "*", r"cbfcn_kural_tabani\(|\.local_probas\("),
    ],
}


def ara(dosya, ifade, haric=()):
    """Kaynakta ifadeyi arar -> [(dosya, satır no, satır)]."""
    if dosya == "*":
        dosyalar = [p for p in sorted(SRC.glob("*.py")) if p.name not in haric]
    else:
        dosyalar = [SRC / dosya]
    bulunan = []
    for p in dosyalar:
        for no, satir in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
            if re.search(ifade, satir):
                bulunan.append((p.name, no, satir.strip()))
    return bulunan


def satir(dosya, ifade):
    """İfadenin geçtiği ilk satırın numarası."""
    return ara(dosya, ifade)[0][1]


def nerede():
    for grup, maddeler in ARAMA.items():
        kendi = {d for _, d, _ in maddeler if d != "*"} | {"kural_goster.py"}
        print("\n" + "=" * 78 + f"\n{grup}: kodda nerede?\n" + "=" * 78)
        for baslik, dosya, ifade in maddeler:
            print(f"\n• {baslik}")
            for ad, no, kod in ara(dosya, ifade, haric=kendi):
                print(f"    src/{ad}:{no:<4} {kod[:90]}")


def egit():
    import numpy as np
    from sklearn.model_selection import train_test_split

    import mamdani_triage as mt
    from cbfcn import CBFCNClassifier
    from data_prep import load_vifd
    from models import base_models

    X, y = load_vifd()
    Xtr, Xte, ytr, yte = train_test_split(X.values, y, test_size=0.2, stratify=y, random_state=0)
    print("Model eğitiliyor (CBFCN-XGB, seed = 0, 30-60 sn) ...", flush=True)
    m = CBFCNClassifier(base_models(0)["XGB"], n_clusters=8, noise=True, random_state=0).fit(Xtr, ytr)
    oran = mt.kume_oranlari(m.membership(Xtr), ytr)
    skor = m.predict_proba(Xte)[:, 1]
    risk = mt.kume_riski(m.membership(Xte), oran)
    F = mt.ateslenme_matrisi(skor, risk)
    return dict(X=X, Xtr=Xtr, Xte=Xte, ytr=ytr, yte=np.asarray(yte), m=m, skor=skor, risk=risk, F=F)


def hepsi():
    import numpy as np
    import pandas as pd

    import mamdani_triage as mt
    from kural_tabani import cbfcn_kural_tabani

    c = egit()
    F, yte, m = c["F"], c["yte"], c["m"]
    ilk = satir("mamdani_triage.py", r"^KURALLAR = \[")

    print("\n" + "=" * 78 + "\nA) MAMDANİ KURAL TABANI (9 kural)\n" + "=" * 78)
    satirlar = []
    for k, (s_t, r_t, o_t) in enumerate(mt.KURALLAR):
        ates = F[:, k] > 0
        satirlar.append({
            "Kural": f"K{k + 1}",
            "EĞER skor": TR[s_t], "VE risk": TR[r_t], "İSE": TR[o_t],
            "Tanım satırı": ilk + 1 + k,
            "Tetiklendiği dosya": int(ates.sum()),
            "Bu dosyalarda gerçek dolandırıcılık %": round(100 * yte[ates].mean(), 1) if ates.any() else float("nan"),
        })
    print(pd.DataFrame(satirlar).to_string(index=False))
    print(f"(Test seti: {len(yte)} dosya. Bir dosyada birden çok kural aynı anda tetiklenebilir.)")

    print("\n" + "=" * 78 + "\nB) CBFCN KURAL TABANI (8 küme + 1 gürültü kümesi = 9 kural)\n" + "=" * 78)
    kt = cbfcn_kural_tabani(m, c["Xtr"], c["ytr"], c["X"].columns).drop(columns=["O HALDE (sonuç)"])
    U = m.membership(c["Xte"])
    kt["Testte μ > 0,1 dosya"] = (U > 0.1).sum(axis=0)
    print(kt.to_string(index=False))
    print("Her kural: EĞER dosya K_k kümesine μ_k derecesinde aitse O HALDE P = f_k(x, μ_k);"
          "  çıkış = Σ μ_k·P_k / Σ μ_k")

    nerede()


def tek(n):
    import numpy as np

    import mamdani_triage as mt
    from kural_tabani import cbfcn_kural_tabani

    k = n - 1
    c = egit()
    F, skor, risk, yte, m = c["F"], c["skor"], c["risk"], c["yte"], c["m"]

    # ------------------------------------------------------------------ A) Mamdani kuralı
    s_t, r_t, o_t = mt.KURALLAR[k]
    dongu = satir("mamdani_triage.py", r"for s_term, r_term, out_term in KURALLAR")
    print("\n" + "=" * 78)
    print(f"A) MAMDANİ KURAL K{n}:  EĞER skor {TR[s_t]} VE küme riski {TR[r_t]} İSE {TR[o_t]}")
    print("=" * 78)
    tanim = satir("mamdani_triage.py", rf"# K{n}\b")
    print(f"Tanım      : src/mamdani_triage.py satır {tanim}  (KURALLAR listesinin {n}. elemanı)")
    print(f"Çalıştığı  : src/mamdani_triage.py satır {dongu}-{dongu + 4} (infer içindeki döngü, {n}. tur)")
    print(f"            {satir('mamdani_triage.py', r'w = min[(]')}: w = min(μ_skor[{s_t}], μ_risk[{r_t}])"
          "   -> VE = min, ateşleme derecesi")
    print(f"            {satir('mamdani_triage.py', r'clipped = np.minimum')}: {TR[o_t]} kümesi w seviyesinde kırpılır  (min)")
    print(f"            {satir('mamdani_triage.py', r'aggregated = np.maximum')}: diğer kuralların çıktılarıyla birleştirilir  (max)")
    grid = np.linspace(0, 1, 10001)
    s_rng = grid[mt.SKOR_TERIMLERI[s_t](grid) > 0]
    r_rng = grid[mt.RISK_TERIMLERI[r_t](grid) > 0]
    print(f"Ne zaman tetiklenir: skor {s_rng.min():.3f}–{s_rng.max():.3f} aralığında VE "
          f"risk {r_rng.min():.3f}–{r_rng.max():.3f} aralığında olduğunda (iki üyelik de > 0)")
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
    kt = cbfcn_kural_tabani(m, c["Xtr"], c["ytr"], c["X"].columns).iloc[k]
    dongu = satir("cbfcn.py", r"for k in range\(n_rules\)")
    print("\n" + "=" * 78)
    print(f"B) CBFCN KURAL {kt['Kural']}:  EĞER {kt['EĞER (öncül)']}  O HALDE P = f_{kt['Kural']}(x, μ)")
    print("=" * 78)
    print(f"Ağırlık ≈ {kt['Ağırlık (≈dosya)']} dosya, kümedeki dolandırıcılık %{kt['Dolandırıcılık %']}, "
          f"alt örneklem {kt['Alt örneklem']}, α = {kt['α']}")
    print(f"Tanım / eğitim : src/cbfcn.py satır {dongu}-{dongu + 10} (k = {k}): "
          "μ > α olan dosyalarla kuralın modeli eğitilir")
    print(f"Tetiklenme     : src/cbfcn.py satır {satir('cbfcn.py', r'def membership[(]')}-"
          f"{satir('cbfcn.py', r'return memberships_from_distances')}: dosyanın bu kümeye üyeliği μ (ateşleme derecesi)")
    print(f"Çıkış          : src/cbfcn.py satır {satir('cbfcn.py', r'P = np.column_stack')} (kuralın olasılığı P), "
          f"satır {satir('cbfcn.py', r'proba = [(]P')} (Eş. 13 ağırlıklı ortalama)")
    P, U = m.local_probas(c["Xte"])
    j = int(np.argmax(U[:, k]))
    katki = P[j, k] * U[j, k] / U[j].sum()
    print(f"\nÖrnek dosya #{j} (bu kurala en çok ait olan): μ = {U[j, k]:.2f}, kuralın olasılığı P = {P[j, k]:.3f}, "
          f"Eş. 13'e katkısı = {katki:.3f}, toplam sonuç = {(P[j] * U[j]).sum() / U[j].sum():.3f}")


if __name__ == "__main__":
    arg = sys.argv[1].lower() if len(sys.argv) > 1 else "hepsi"
    if arg == "nerede":
        nerede()
    elif arg == "hepsi":
        hepsi()
    elif arg.isdigit() and 1 <= int(arg) <= 9:
        tek(int(arg))
    else:
        sys.exit("Kullanım: python src/kural_goster.py [nerede | hepsi | 1-9]")
