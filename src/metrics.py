"""
Değerlendirme metrikleri.

Makaledeki altı metrik: Accuracy, Brier skoru, H-measure, AUC, Sensitivity, Specificity (+ AvgR sıralaması).
Dengesiz veri için ödev yönergesinin istediği ekler: Precision, F1, karışıklık matrisi.
"""
import numpy as np
import pandas as pd
from scipy.stats import beta
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve


def h_measure(y_true, score, a=2.0, b=None, n_grid=2001):
    """
    H-measure (Hand, 2009). Maliyet dağılımı Beta(a, b).

    Makale "Beta(2, 2)" dese de R 'hmeasure' paketinin varsayılanı (severity.ratio = π1/π0) şudur:
        a = 2,  b = 1 + π0/π1      (nadir sınıfı kaçırmak daha ağır hata sayılır)
    b=None verilirse bu R varsayılanı kullanılır; makalenin H değerleri bu ayarla uyumludur
    (bkz. README). b=2 verilirse simetrik Beta(2, 2) hesaplanır.

    c ∈ (0,1): bir 0-sınıfı (normal) gözlemi yanlış sınıflamanın göreli maliyeti.
    Eşik t için beklenen kayıp:  Q(t; c) = c·π0·FPR(t) + (1-c)·π1·(1 - TPR(t))
    Sınıflandırıcının kaybı:     L    = ∫ min_t Q(t; c) · Beta(c; a, b) dc
    Hiçbir şey bilmeyen model:   Lmax = ∫ min(c·π0, (1-c)·π1) · Beta(c; a, b) dc
    H = 1 - L / Lmax   (0 = işe yaramaz, 1 = mükemmel)

    Not: Q, ROC noktalarında doğrusal olduğundan minimum, ROC'nin dışbükey zarfı üzerindedir;
    bu yüzden tüm ROC noktaları üzerinden minimum almak yeterlidir.
    """
    y_true = np.asarray(y_true)
    pi1 = y_true.mean()
    pi0 = 1 - pi1
    if b is None:
        b = 1 + (a - 1) * pi0 / pi1
    fpr, tpr, _ = roc_curve(y_true, score)
    c = np.linspace(0, 1, n_grid)[1:-1]
    w = beta.pdf(c, a, b)
    Q = c[:, None] * pi0 * fpr[None, :] + (1 - c[:, None]) * pi1 * (1 - tpr[None, :])
    L = np.trapezoid(Q.min(axis=1) * w, c)
    Lmax = np.trapezoid(np.minimum(c * pi0, (1 - c) * pi1) * w, c)
    return float(1 - L / Lmax)


def evaluate(y_true, proba, pred):
    """Tek bir modelin test sonuçları -> sözlük."""
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    sens = tp / (tp + fn) if tp + fn else 0.0
    spec = tn / (tn + fp) if tn + fp else 0.0
    prec = tp / (tp + fp) if tp + fp else 0.0
    f1 = 2 * prec * sens / (prec + sens) if prec + sens else 0.0
    return {
        "Accuracy": (tp + tn) / len(y_true),
        "Brier": float(np.mean((proba - y_true) ** 2)),
        "H": h_measure(y_true, proba),
        "AUC": roc_auc_score(y_true, proba),
        "Sensitivity": sens,      # = Recall: yakalanan dolandırıcılık oranı
        "Specificity": spec,      # doğru tanınan normal dosya oranı
        "Precision": prec,        # "dolandırıcılık" dediklerimizin ne kadarı gerçekten öyle
        "F1": f1,
        "TP": tp, "FP": fp, "FN": fn, "TN": tn,
    }


PAPER_METRICS = ["Accuracy", "Brier", "H", "AUC", "Sensitivity", "Specificity"]


def average_rank(df, metrics=PAPER_METRICS):
    """
    Lessmann vd. (2015) sıralaması (makaledeki AvgR): her metrikte modeller 1..N sıralanır
    (Brier için küçük olan, diğerlerinde büyük olan iyidir), sonra sıraların ortalaması alınır.
    """
    ranks = pd.DataFrame(index=df.index)
    for m in metrics:
        ranks[m] = df[m].rank(ascending=(m == "Brier"))
    return ranks.mean(axis=1)
