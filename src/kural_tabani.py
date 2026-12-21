"""
CBFCN'nin örtük bulanık kural tabanını okunur bir tabloya çevirir.

CBFCN'de her küme bir bulanık kuraldır (Sugeno tipi):
    Kural k:  EĞER dosya K_k kümesine μ_k derecesinde aitse
              O HALDE dolandırıcılık olasılığı P_k = f_k(x, μ_k)
Çıkış, kuralların ateşleme dereceleriyle (üyeliklerle) ağırlıklı ortalanır (Eş. 13).

Öncülü (EĞER kısmı) okunur yazmak için küme merkezleri dilsel terimlerle özetlenir.
Ölçeklemesiz kümelemede uzaklığı Age ve Deductible belirlediği için (bkz. rapor Bölüm 6.1)
merkezler bu iki değişkenle tanımlanır.
"""
import numpy as np
import pandas as pd

from mamdani_triage import kume_oranlari


def yas_terimi(yas):
    return "genç" if yas < 30 else ("orta yaşlı" if yas < 50 else "ileri yaşlı")


def muafiyet_terimi(muafiyet):
    if muafiyet < 450:
        return "standart"
    return "yüksek" if muafiyet < 600 else "çok yüksek"


def cbfcn_kural_tabani(model, X_train, y_train, feature_names):
    """Eğitilmiş bir CBFCNClassifier'ın kural tabanı -> DataFrame (her satır bir kural)."""
    U = model.membership(X_train)
    oran = kume_oranlari(U, y_train)
    names = list(feature_names)
    i_yas, i_muaf = names.index("Age"), names.index("Deductible")
    temel = type(model.base_estimator).__name__
    if temel == "Pipeline":
        temel = type(model.base_estimator.steps[-1][1]).__name__

    satirlar = []
    for k in range(U.shape[1]):
        gurultu = model.noise and k == U.shape[1] - 1
        if gurultu:
            ad, oncul = "Gürültü", "dosya hiçbir tipik gruba benzemiyorsa (her merkeze uzaklık > δ)"
        else:
            c = model.centers_x_[k]
            ad = f"K{k + 1}"
            oncul = (f"Yaş {yas_terimi(c[i_yas])} (≈{c[i_yas]:.0f}) VE "
                     f"Muafiyet {muafiyet_terimi(c[i_muaf])} (≈{c[i_muaf]:.0f} $)")
        satirlar.append({
            "Kural": ad,
            "EĞER (öncül)": oncul,
            "Ağırlık (≈dosya)": int(round(U[:, k].sum())),
            "Dolandırıcılık %": round(100 * oran[k], 1),
            "Alt örneklem": model.subset_sizes_[k],
            "α": model.used_alpha_[k],
            "O HALDE (sonuç)": f"P = f_{ad}(x, μ)  [{temel}]",
        })
    return pd.DataFrame(satirlar)
