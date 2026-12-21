"""
Sunum ve README için tüm grafikler.  Çalıştırma:  python src/plots.py
(Önce src/experiment.py çalışmış olmalı; tablolar results/tables altından okunur.)
"""
from pathlib import Path

import matplotlib
import matplotlib.ticker
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split

from cbfcn import CBFCNClassifier, ThresholdedClassifier
from data_prep import load_vifd
from fuzzy_clustering import FuzzyKMeans, FuzzyKMeansNoise
from models import base_models

matplotlib.use("Agg")
ROOT = Path(__file__).resolve().parents[1]
FIG, TAB, PAPER = ROOT / "results" / "figures", ROOT / "results" / "tables", ROOT / "data" / "makale"

# Renkler (doğrulanmış kategorik paletin ilk 3 slotu; yöntem kimliği hep aynı renkte)
C_ML, C_CBFC, C_CBFCN = "#2a78d6", "#eb6834", "#1baf7a"
METHOD_COLORS = {"ML": C_ML, "CBFC": C_CBFC, "CBFCN": C_CBFCN}
METHOD_LABELS = {"ML": "Geleneksel ML", "CBFC": "CBFC (FKM)", "CBFCN": "CBFCN (FKMN)"}
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
ALGOS = ["LR", "DT", "RF", "XGB", "LGBM", "CB"]

plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 200, "savefig.bbox": "tight",
    "font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "legend.frameon": False, "axes.titleweight": "bold", "axes.titlesize": 11,
})


def save(fig, name):
    fig.savefig(FIG / name, facecolor="white")
    plt.close(fig)
    print("kaydedildi:", name)


# ----------------------------------------------------------------------------- 1. Sınıf dengesizliği
def fig_class_balance(y):
    fig, ax = plt.subplots(figsize=(5, 2.4))
    counts = [(y == 0).sum(), (y == 1).sum()]
    bars = ax.barh(["Dolandırıcılık", "Normal"], counts[::-1], color=C_ML, height=0.55)
    for b, c in zip(bars, counts[::-1]):
        ax.text(b.get_width() + 150, b.get_y() + b.get_height() / 2,
                f"{c:,} (%{100 * c / len(y):.1f})".replace(",", "X").replace(".", ",").replace("X", "."), va="center", color=INK)
    ax.set_xlim(0, max(counts) * 1.3)
    ax.set_xlabel("Hasar dosyası sayısı")
    ax.set_title("VIFD: 15.100 dosyanın yalnızca %5,9'u dolandırıcılık", loc="left")
    ax.grid(axis="y", visible=False)
    save(fig, "01_sinif_dagilimi.png")


# ----------------------------------------------------------------------------- 2. Oyuncak örnek FKM vs FKMN
def fig_toy_noise():
    rng = np.random.default_rng(1)
    X = np.vstack([rng.normal([0, 0], 0.5, (100, 2)), rng.normal([4, 0], 0.5, (100, 2)),
                   rng.uniform([-4, 4], [8, 10], (15, 2))])
    fkm, fkmn = FuzzyKMeans(2).fit(X), FuzzyKMeansNoise(2).fit(X)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharex=True, sharey=True)
    for ax, model, title in [(axes[0], fkm, "Klasik FKM: aykırılar merkezleri yukarı çeker"),
                             (axes[1], fkmn, "FKMN: aykırılar gürültü kümesine gider")]:
        if model is fkmn:
            sc = ax.scatter(X[:, 0], X[:, 1], c=model.u_[:, -1], cmap="Blues", vmin=0, vmax=1,
                            s=22, edgecolor="white", linewidth=0.4)
            fig.colorbar(sc, ax=ax, label="Gürültü kümesi üyeliği", fraction=0.046)
        else:
            ax.scatter(X[:, 0], X[:, 1], c="#9a9893", s=22, edgecolor="white", linewidth=0.4)
        ax.scatter(*model.cluster_centers_.T, marker="X", s=160, c=C_CBFC, edgecolor="white",
                   linewidth=1.2, label="Küme merkezi", zorder=5)
        for cx, cy in model.cluster_centers_:
            ax.annotate(f"y={cy:.2f}", (cx, cy), xytext=(8, -14), textcoords="offset points", color=INK)
        ax.axhline(0, color=INK2, lw=0.8, ls="--")
        ax.set_title(title, loc="left", fontsize=10)
    axes[0].legend(loc="upper left")
    fig.suptitle("Gürültü kümesinin etkisi (2 gerçek küme + 15 aykırı nokta; gerçek merkezler y=0)",
                 x=0.02, ha="left", fontsize=10, color=INK2)
    save(fig, "02_oyuncak_fkm_vs_fkmn.png")


# ----------------------------------------------------------------------------- 3. SIL.F: makale vs biz
def fig_silhouette():
    ours = pd.read_csv(TAB / "silf_bizim.csv")
    paper = pd.read_csv(PAPER / "tablo4_silf.csv").query("veri == 'VIFD'")
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2), sharey=True)
    for ax, algo in zip(axes, ["FKM", "FKMN"]):
        p = paper[paper.algoritma == algo].iloc[0][[f"k{k}" for k in range(3, 11)]].astype(float).values
        o = ours[ours.algoritma == algo].sort_values("k")["SIL.F"].values
        ks = np.arange(3, 11)
        ax.plot(ks, p, color=C_ML, lw=2, marker="o", ms=6, label="Makale (Tablo 4)")
        ax.plot(ks, o, color=C_CBFC, lw=2, marker="s", ms=6, label="Bizim uygulama")
        best_p = 4 if algo == "FKM" else 8
        ax.annotate(f"makalenin seçimi k={best_p}", (best_p, p[best_p - 3]), xytext=(10, 4),
                    textcoords="offset points", ha="left", color=INK, fontsize=9)
        ax.set_title(algo, loc="left", pad=12)
        ax.set_xlabel("Küme sayısı k")
    axes[0].set_ylabel("Bulanık siluet (SIL.F)")
    axes[0].legend(loc="lower left")
    save(fig, "03_silf_makale_vs_bizim.png")


# ----------------------------------------------------------------------------- 4-5. Üyelikler
def fit_cbfcn_demo(X, y):
    """Görseller için tek bölmede (seed=0) CBFC ve CBFCN kümelemesi."""
    Xtr, Xte, ytr, yte = train_test_split(X.values, y, test_size=0.2, stratify=y, random_state=0)
    xgb = base_models(0)["XGB"]
    models = {
        "ML": ThresholdedClassifier(xgb).fit(Xtr, ytr),
        "CBFC": CBFCNClassifier(xgb, n_clusters=4, noise=False, random_state=0).fit(Xtr, ytr),
        "CBFCN": CBFCNClassifier(xgb, n_clusters=8, noise=True, random_state=0).fit(Xtr, ytr),
    }
    return Xtr, Xte, ytr, yte, models


def fig_cluster_fraud_rates(Xtr, ytr, models):
    """Makale Şekil 2 karşılığı: kümelerdeki dolandırıcılık oranı (üyelik ağırlıklı)."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), gridspec_kw={"width_ratios": [4, 9]}, sharey=True)
    overall = ytr.mean()
    for ax, key in zip(axes, ["CBFC", "CBFCN"]):
        U = models[key].membership(Xtr)
        rate = (U * ytr[:, None]).sum(0) / U.sum(0)
        size = U.sum(0)
        labels = [f"K{k + 1}" for k in range(U.shape[1])]
        if key == "CBFCN":
            labels[-1] = "Gürültü"
        ticks = [f"{lab}\n{s_:,.0f}".replace(",", ".") for lab, s_ in zip(labels, size)]
        ax.bar(ticks, rate * 100, color=METHOD_COLORS[key], width=0.65)
        ax.tick_params(axis="x", labelsize=8)
        ax.axhline(overall * 100, color=INK2, ls="--", lw=1)
        ax.text(-0.45, overall * 100 + 0.5, f"genel oran %{overall * 100:.1f}".replace(".", ","),
                ha="left", fontsize=8, color=INK2)
        ax.set_title(METHOD_LABELS[key], loc="left")
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Kümedeki dolandırıcılık oranı (%)")
    fig.text(0.01, -0.04, "Etiketlerin altındaki sayı: kümenin üyelik toplamı (≈ dosya sayısı), eğitim verisi, seed=0",
             fontsize=8, color=INK2)
    save(fig, "04_kume_dolandiricilik_oranlari.png")


def fig_cluster_profile(X, Xtr, models):
    """Kümeleri ne belirliyor? Ölçeklemesiz kümelemede merkezlerin Age ve Deductible değerleri."""
    cols = list(X.columns)
    i_age, i_ded = cols.index("Age"), cols.index("Deductible")
    model = models["CBFCN"]
    U = model.membership(Xtr)
    fig, ax = plt.subplots(figsize=(7, 3.8))
    rng = np.random.default_rng(0)
    jitter = rng.normal(0, 6, len(Xtr))
    sc = ax.scatter(Xtr[:, i_age], Xtr[:, i_ded] + jitter, c=U[:, -1], cmap="Blues", vmin=0,
                    vmax=max(0.5, U[:, -1].max()), s=6, alpha=0.8, linewidths=0)
    ax.scatter(model.centers_x_[:, i_age], model.centers_x_[:, i_ded], marker="X", s=140,
               c=C_CBFC, edgecolor="white", linewidth=1.2, label="FKMN küme merkezleri", zorder=5)
    fig.colorbar(sc, ax=ax, label="Gürültü kümesi üyeliği")
    ax.set_xlabel("Age (yaş)")
    ax.set_ylabel("Deductible (muafiyet, $) + titreşim")
    ax.set_title("Ölçeklemesiz kümelemede kümeleri Age ve Deductible belirliyor", loc="left")
    ax.legend(loc="upper right")
    save(fig, "05_kume_profili_age_deductible.png")


def fig_membership_distributions(Xtr, ytr, models):
    U_n = models["CBFCN"].membership(Xtr)
    U_c = models["CBFC"].membership(Xtr)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.2))
    bins = np.linspace(0, 1, 26)
    ax = axes[0]
    values = U_c.max(1)
    for cls, color, lab in [(0, C_ML, "Normal"), (1, C_CBFC, "Dolandırıcılık")]:
        ax.hist(values[ytr == cls], bins=bins, density=True, histtype="step", lw=2, color=color,
                label=f"{lab} (ortalama " + f"{values[ytr == cls].mean():.2f}".replace(".", ",") + ")")
    ax.set_title("CBFC: en yüksek küme üyeliği", loc="left")
    ax.set_xlabel("Üyelik derecesi μ")
    ax.set_ylabel("Yoğunluk")
    ax.legend(loc="upper left")
    # Gürültü üyeliği: eşiği aşan dosya oranı (sınıf bazında)
    ax = axes[1]
    ths = [0.01, 0.05, 0.1, 0.2]
    x = np.arange(len(ths))
    for j, (cls, color, lab) in enumerate([(0, C_ML, "Normal"), (1, C_CBFC, "Dolandırıcılık")]):
        share = [100 * (U_n[ytr == cls, -1] > t).mean() for t in ths]
        ax.bar(x + (j - 0.5) * 0.36, share, width=0.34, color=color, label=lab)
        for xi, v in zip(x, share):
            ax.text(xi + (j - 0.5) * 0.36, v + 0.05, f"%{v:.1f}".replace(".", ","), ha="center", fontsize=8, color=INK)
    ax.set_xticks(x, [f"μ_gür >\n{t}".replace(".", ",") for t in ths])
    ax.set_ylabel("Dosyaların yüzdesi")
    ax.set_title("CBFCN: gürültü kümesi neredeyse boş kalıyor", loc="left")
    ax.legend(loc="upper right")
    ax.grid(axis="x", visible=False)
    save(fig, "06_uyelik_dagilimlari.png")


# ----------------------------------------------------------------------------- 7. Yöntem karşılaştırması
def fig_method_comparison():
    df = pd.read_csv(TAB / "ozet_esik_optimize.csv")
    metrics = [("AUC", "AUC"), ("H", "H-measure"), ("Sensitivity", "Duyarlılık (Recall)"), ("F1", "F1")]
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.4))
    x = np.arange(len(ALGOS))
    for ax, (m, label) in zip(axes, metrics):
        for j, method in enumerate(["ML", "CBFC", "CBFCN"]):
            vals = [df[(df.algo == a) & (df.method == method)][m].values[0] for a in ALGOS]
            ax.plot(x + (j - 1) * 0.18, vals, "o", ms=8, color=METHOD_COLORS[method], mec="white", mew=1.2,
                    label=METHOD_LABELS[method], zorder=3)
        ax.set_xticks(x, ALGOS, fontsize=8.5)
        ax.set_xlim(-0.6, len(ALGOS) - 0.4)
        ax.set_title(label, loc="left")
        ax.grid(axis="x", visible=False)
        span = df[m].max() - df[m].min()
        ax.set_ylim(df[m].min() - 0.15 * span, df[m].max() + 0.15 * span)
    axes[0].legend(loc="upper left", bbox_to_anchor=(0, -0.12), ncol=3)
    fig.suptitle("Bizim sonuçlar: 5 bölmenin ortalaması (eşik eğitimde optimize, makale Adım 7); eksenler sıfırdan başlamaz",
                 x=0.01, ha="left", color=INK2, fontsize=10)
    save(fig, "07_yontem_karsilastirma.png")


def fig_paper_vs_ours():
    ours = pd.read_csv(TAB / "ozet_esik_0.5.csv").set_index("model")
    paper = pd.read_csv(PAPER / "tablo6_vifd.csv").set_index("model")
    common = [m for m in paper.index if m in ours.index]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, m in zip(axes, ["AUC", "H"]):
        lo = min(paper.loc[common, m].min(), ours.loc[common, m].min()) - 0.03
        hi = max(paper.loc[common, m].max(), ours.loc[common, m].max()) + 0.03
        ax.plot([lo, hi], [lo, hi], color=INK2, lw=1, ls="--")
        for method in ["ML", "CBFC", "CBFCN"]:
            sel = [c for c in common if ours.loc[c, "method"] == method]
            ax.scatter(paper.loc[sel, m], ours.loc[sel, m], s=60, color=METHOD_COLORS[method],
                       edgecolor="white", linewidth=1.5, label=METHOD_LABELS[method], zorder=3)
            for c in sel:
                if ours.loc[c, m] - paper.loc[c, m] > 0.04:   # yalnızca belirgin farkları etiketle
                    ax.annotate(c, (paper.loc[c, m], ours.loc[c, m]), xytext=(5, 4),
                                textcoords="offset points", fontsize=8, color=INK)
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_xlabel(f"Makale {m} (Tablo 6)")
        ax.set_ylabel(f"Bizim {m}")
        ax.set_title(f"{m}: çizginin üstü = bizim değer daha yüksek", loc="left")
    axes[0].legend(loc="lower right")
    fig.text(0.01, -0.03, "AUC ve H eşikten bağımsızdır. Etiketli noktalar: bizim değer makaledekinden 0,04'ten fazla yüksek.",
             fontsize=8, color=INK2)
    save(fig, "08_makale_vs_bizim.png")


# ----------------------------------------------------------------------------- 9-10. XGB detay
def fig_confusion_and_roc(Xte, yte, models):
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.3), sharey=True)
    fig.subplots_adjust(wspace=0.08)
    for ax, key in zip(axes, ["ML", "CBFC", "CBFCN"]):
        model = models[key]
        cm = confusion_matrix(yte, model.predict(Xte), labels=[0, 1])
        ax.imshow(cm, cmap="Blues", vmin=0, vmax=cm.max() * 1.6)
        for (i, j), v in np.ndenumerate(cm):
            ax.text(j, i, f"{v}", ha="center", va="center", fontsize=13, color=INK, fontweight="bold")
        ax.set_xticks([0, 1], ["Normal", "Dolandırıcılık"])
        ax.set_yticks([0, 1], ["Normal", "Dolandırıcılık"])
        ax.set_xlabel("Tahmin")
        ax.grid(False)
        name = "XGB" if key == "ML" else f"{key}-XGB"
        ax.set_title(f"{name} (eşik {model.threshold_:.2f})".replace(".", ","), loc="left")
    axes[0].set_ylabel("Gerçek")
    save(fig, "09_karisiklik_matrisleri_xgb.png")

    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    for key in ["ML", "CBFC", "CBFCN"]:
        p = models[key].predict_proba(Xte)[:, 1]
        fpr, tpr, _ = roc_curve(yte, p)
        name = "XGB" if key == "ML" else f"{key}-XGB"
        ax.plot(fpr, tpr, lw=2, color=METHOD_COLORS[key], label=f"{name} (AUC {roc_auc_score(yte, p):.3f})")
    ax.plot([0, 1], [0, 1], color=INK2, lw=1, ls="--")
    ax.set_xlabel("Yanlış pozitif oranı (1 - özgüllük)")
    ax.set_ylabel("Doğru pozitif oranı (duyarlılık)")
    ax.set_title("ROC eğrileri (test, seed=0)", loc="left")
    ax.legend(loc="lower right")
    save(fig, "10_roc_xgb.png")


def fig_threshold_effect():
    a = pd.read_csv(TAB / "ozet_esik_0.5.csv").set_index("model")
    b = pd.read_csv(TAB / "ozet_esik_optimize.csv").set_index("model")
    order = [m for m in b.sort_values("Sensitivity").index]
    fig, ax = plt.subplots(figsize=(7, 5))
    yy = np.arange(len(order))
    ax.hlines(yy, a.loc[order, "Sensitivity"], b.loc[order, "Sensitivity"], color=GRID, lw=3)
    ax.scatter(a.loc[order, "Sensitivity"], yy, color=C_ML, s=40, label="Eşik 0,5", zorder=3)
    ax.scatter(b.loc[order, "Sensitivity"], yy, color=C_CBFC, s=40, label="Optimize eşik (Adım 7)", zorder=3)
    ax.set_yticks(yy, order, fontsize=8)
    ax.set_xlabel("Duyarlılık: yakalanan dolandırıcılık oranı")
    ax.set_title("Eşik seçimi duyarlılığı yöntemden çok daha fazla etkiliyor", loc="left")
    ax.legend(loc="upper left", bbox_to_anchor=(0, -0.1), ncol=2)
    ax.grid(axis="y", visible=False)
    save(fig, "11_esik_etkisi.png")


# ----------------------------------------------------------------------------- 14. Ablasyon
def fig_ablation():
    path = TAB / "ablasyon.csv"
    if not path.exists():
        print("ablasyon.csv yok, atlandı (önce src/ablation.py)")
        return
    df = pd.read_csv(path)
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    for ax, algo in zip(axes, ["LR", "XGB"]):
        sub = df[df.algo == algo]
        base = sub[sub.ayar.str.startswith("ML")]["AUC"].values[0]
        sub = sub[~sub.ayar.str.startswith("ML")].iloc[::-1]
        yy = np.arange(len(sub))
        colors = [C_CBFC if a.startswith("CBFC ") else C_CBFCN for a in sub.ayar]
        ax.axvline(base, color=C_ML, lw=2, ls="--")
        ax.hlines(yy, base, sub.AUC, color=GRID, lw=3)
        ax.scatter(sub.AUC, yy, c=colors, s=70, edgecolor="white", linewidth=1.2, zorder=3)
        for y_, v in zip(yy, sub.AUC):
            ax.text(v + (0.0012 if v >= base else -0.0012), y_, f"{v:.3f}".replace(".", ","), va="center",
                    ha="left" if v >= base else "right", fontsize=8, color=INK)
        ax.set_yticks(yy, sub.ayar)
        ax.set_title(f"Temel model: {algo}  (kesikli çizgi = geleneksel {algo}, " + f"{base:.3f})".replace(".", ","),
                     loc="left", fontsize=10)
        ax.set_xlabel("Test AUC (3 bölme ortalaması)")
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(5))
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.3f}".replace(".", ",")))
        lo, hi = min(sub.AUC.min(), base), max(sub.AUC.max(), base)
        ax.set_xlim(lo - 0.006, hi + 0.006)
        ax.grid(axis="y", visible=False)
    fig.suptitle("Ablasyon: hangi ayar fark yaratıyor? (turuncu = CBFC, yeşil = CBFCN)", x=0.01, ha="left",
                 color=INK2, fontsize=10)
    save(fig, "14_ablasyon.png")


# ----------------------------------------------------------------------------- 12-13. Mamdani triyaj
def fig_triage():
    from mamdani_triage import ONCELIK_EVRENI, ONCELIK_TERIMLERI, RISK_TERIMLERI, SKOR_TERIMLERI, infer
    term_colors = [C_ML, C_CBFC, C_CBFCN]
    nice = {"dusuk": "düşük", "orta": "orta", "yuksek": "yüksek", "rutin": "rutin",
            "ek_belge": "ek belge", "uzman_incelemesi": "uzman incelemesi"}
    fig, axes = plt.subplots(1, 3, figsize=(12, 2.8))
    for ax, terms, x, title in [(axes[0], SKOR_TERIMLERI, np.linspace(0, 1, 501), "Girdi 1: CBFCN skoru"),
                                (axes[1], RISK_TERIMLERI, np.linspace(0, 0.2, 501), "Girdi 2: küme riski (Σ μ·r)")]:
        for (name, f), col in zip(terms.items(), term_colors):
            ax.plot(x, f(x), lw=2, color=col, label=nice[name])
        ax.set_title(title, loc="left")
        ax.legend(loc="center right")
    axes[1].axvline(0.059, color=INK2, ls=":", lw=1)
    axes[1].text(0.063, 1.02, "genel oran %5,9", fontsize=7, color=INK2)
    for (name, mf), col in zip(ONCELIK_TERIMLERI.items(), term_colors):
        axes[2].plot(ONCELIK_EVRENI, mf, lw=2, color=col, label=nice[name])
    axes[2].set_title("Çıkış: inceleme önceliği (0-100)", loc="left")
    axes[2].legend(loc="center", fontsize=8)
    axes[0].set_ylabel("μ")
    save(fig, "12_mamdani_uyelik_fonksiyonlari.png")

    grid_s, grid_r = np.linspace(0, 0.6, 61), np.linspace(0.03, 0.20, 52)
    Z = np.array([[infer(a, b) for a in grid_s] for b in grid_r])
    fig, ax = plt.subplots(figsize=(6, 3.8))
    im = ax.imshow(Z, origin="lower", aspect="auto", cmap="Blues", vmin=0, vmax=100,
                   extent=[grid_s[0], grid_s[-1], grid_r[0], grid_r[-1]])
    fig.colorbar(im, ax=ax, label="Öncelik puanı (COA)")
    ax.set_xlabel("CBFCN dolandırıcılık skoru")
    ax.set_ylabel("Küme riski")
    ax.set_title("Mamdani karar yüzeyi (9 kural, min-max, COA)", loc="left")
    ax.grid(False)
    save(fig, "13_mamdani_karar_yuzeyi.png")


def rule_tables(X, Xtr, ytr, Xte, yte, models):
    """Kural tabanı tabloları (CBFCN'nin 9 kuralı + Mamdani'nin 9 kuralı) -> results/tables/*.csv"""
    import mamdani_triage as mt
    from kural_tabani import cbfcn_kural_tabani
    m = models["CBFCN"]
    cbfcn_kural_tabani(m, Xtr, ytr, X.columns).to_csv(TAB / "cbfcn_kural_tabani.csv", index=False)

    oran = mt.kume_oranlari(m.membership(Xtr), ytr)
    skor = m.predict_proba(Xte)[:, 1]
    risk = mt.kume_riski(m.membership(Xte), oran)
    F = mt.ateslenme_matrisi(skor, risk)
    nice = {"dusuk": "düşük", "orta": "orta", "yuksek": "yüksek", "rutin": "rutin", "ek_belge": "ek belge",
            "uzman_incelemesi": "uzman incelemesi"}
    pd.DataFrame([{"Kural": f"K{i + 1}", "Skor": nice[a], "Risk": nice[b], "Sonuç": nice[c],
                   "Ateşlenen dosya": int((F[:, i] > 0).sum()), "En yüksek ateşleme": round(float(F[:, i].max()), 2)}
                  for i, (a, b, c) in enumerate(mt.KURALLAR)]).to_csv(TAB / "mamdani_kurallar.csv", index=False)
    karar = np.array([mt.priority_label(p) for p in mt.infer_many(skor, risk)])
    rows = []
    for k in ["rutin", "ek_belge", "uzman_incelemesi"]:
        sel = karar == k
        rows.append({"Karar": nice[k], "Dosya": int(sel.sum()), "Pay %": round(100 * sel.mean(), 1),
                     "Dolandırıcılık %": round(100 * yte[sel].mean(), 1)})
    pd.DataFrame(rows).to_csv(TAB / "mamdani_sonuc.csv", index=False)
    print("kaydedildi: cbfcn_kural_tabani.csv, mamdani_kurallar.csv, mamdani_sonuc.csv")


if __name__ == "__main__":
    FIG.mkdir(parents=True, exist_ok=True)
    X, y = load_vifd()
    fig_class_balance(y)
    fig_toy_noise()
    fig_silhouette()
    Xtr, Xte, ytr, yte, models = fit_cbfcn_demo(X, y)
    fig_cluster_fraud_rates(Xtr, ytr, models)
    fig_cluster_profile(X, Xtr, models)
    fig_membership_distributions(Xtr, ytr, models)
    fig_method_comparison()
    fig_paper_vs_ours()
    fig_confusion_and_roc(Xte, yte, models)
    fig_threshold_effect()
    fig_triage()
    fig_ablation()
    rule_tables(X, Xtr, ytr, Xte, yte, models)
