"""
CBFC / CBFCN — Kümeleme Tabanlı Bulanık Sınıflandırma (gürültü kümeli / kümesiz).

Koç, Başer & Selçuk-Kestel (2024), Applied Soft Computing 167, 112430 — Bölüm 2.2, Şekil 1.
noise=False -> CBFC  (klasik FKM ile; Başer vd. 2023)
noise=True  -> CBFCN (gürültü kümeli FKMN ile; makalenin önerdiği yöntem)

AŞAMA 1 — Bulanık yapı tanımlama (eğitim)          [makaledeki 7 adım]
  1) Girdi-çıktı uzayında z_i = (x_i, y_i) kümelenir (FKM veya FKMN), m = 2.      (Eş. 7-9)
  2) Merkezlerin yalnızca x kısmı kullanılarak girdilerin üyelikleri μ_k,i(x) bulunur. (Eş. 10-11)
  3) Her küme k için girdilere μ, μ², exp(μ), ln(μ) eklenir; μ_k,i > α-kesim olan
     örneklerle o kümenin alt örneklemi oluşturulur.                                  (Eş. 12)
  4) Her alt örneklem için ayrı bir ML sınıflandırıcı (LR, RF, XGB ...) eğitilir.
  5) Her yerel modelin çıktısı sonsal olasılığa (predict_proba) çevrilir.
  6) Yerel olasılıklar üyeliklerle ağırlıklandırılarak tek çıktı elde edilir:
         P_i = Σ_k P_k,i · μ_k,i / Σ_k μ_k,i                                           (Eş. 13)
  7) 0.00, 0.01, ..., 1.00 eşiklerinden eğitim verisinde AUC'yi en büyük yapan seçilir.

AŞAMA 2 — Çıkarım (test)                            [makaledeki 5 adım]
  1) Sabit merkezlerle yeni gözlemlerin üyelikleri hesaplanır.
  2) Üyelikler ve dönüşümleri girdilere eklenir.
  3) Her kümenin modeli olasılık üretir.
  4) Olasılıklar üyeliklerle ağırlıklı ortalanır.
  5) Eğitimde bulunan eşikle 0/1 etiket verilir.

Bulanık mantık açısından yorum: Her küme bir bulanık kuraldır —
  "EĞER dosya Küme_k'ya μ_k derecesinde aitse O HALDE dolandırıcılık olasılığı f_k(x, μ_k)'dır."
Kuralın sonucu sabit bir sayı değil, bir ML modelidir (Türkşen'in "bulanık fonksiyonlar" yaklaşımı).
Çıkış, ateşleme dereceleriyle ağırlıklı ortalama (Sugeno tipi berraklaştırma) ile birleştirilir.
"""
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, clone

from fuzzy_clustering import FuzzyKMeans, FuzzyKMeansNoise, memberships_from_distances, squared_distances

THRESHOLD_GRID = np.round(np.arange(0.0, 1.0001, 0.01), 2)


def membership_transforms(mu):
    """Adım 3'teki kullanıcı tanımlı dönüşümler: [μ, μ², exp(μ), ln(μ)] -> (n, 4) matris."""
    mu = np.clip(mu, 1e-10, 1.0)           # ln(0) tanımsız olduğu için alttan kırpılır
    return np.column_stack([mu, mu ** 2, np.exp(mu), np.log(mu)])


def best_threshold(y_true, proba, grid=THRESHOLD_GRID):
    """
    Adım 7: Her eşik için 0/1 tahminlerin AUC'si hesaplanır, en büyüğü seçilir.
    0/1 tahminlerde ROC eğrisi tek noktadır ve AUC = (duyarlılık + özgüllük) / 2 olur.
    """
    pos, neg = y_true == 1, y_true == 0
    scores = []
    for t in grid:
        pred = proba >= t
        sens = pred[pos].mean()
        spec = (~pred[neg]).mean()
        scores.append((sens + spec) / 2)
    return float(grid[int(np.argmax(scores))])


class CBFCNClassifier(BaseEstimator, ClassifierMixin):
    """
    Parametreler
    ------------
    base_estimator : predict_proba destekleyen herhangi bir scikit-learn sınıflandırıcısı
    n_clusters     : iyi (gerçek) küme sayısı; noise=True ise buna ek olarak 1 gürültü kümesi gelir
    m              : bulanıklaştırıcı üs (makalede 2)
    noise          : True -> CBFCN (FKMN), False -> CBFC (FKM)
    alpha_cut      : alt örneklem eşiği (makalede sayısal değer verilmemiş -> bizim seçimimiz)
    standardize    : kümeleme öncesi z-skor; fclust varsayılanı gibi False (makaleyle uyumlu)
    tune_threshold : True -> Adım 7 uygulanır, False -> 0.5 eşiği
    """

    def __init__(self, base_estimator, n_clusters=4, m=2.0, noise=True, alpha_cut=0.1,
                 delta_scale=1.0, standardize=False, tune_threshold=True, random_state=0):
        self.base_estimator = base_estimator
        self.n_clusters = n_clusters
        self.m = m
        self.noise = noise
        self.alpha_cut = alpha_cut
        self.delta_scale = delta_scale
        self.standardize = standardize
        self.tune_threshold = tune_threshold
        self.random_state = random_state

    # ------------------------------------------------------------------ yardımcılar
    def _scale(self, A):
        return (A - self.mean_) / self.std_ if self.standardize else A

    def membership(self, X):
        """Adım 2 / Çıkarım Adım 1: merkezlerin x kısmına göre girdilerin üyelikleri (Eş. 10-11)."""
        Xs = self._scale(np.asarray(X, dtype=float))
        D2 = squared_distances(Xs, self.centers_x_)
        if self.noise:  # gürültü kümesine uzaklık her örnek için δ (Eş. 4)
            D2 = np.hstack([D2, np.full((len(Xs), 1), self.delta_ ** 2)])
        return memberships_from_distances(D2, self.m)

    def _augment(self, X, mu_k):
        """Adım 3: orijinal girdiler + o kümenin üyeliği ve dönüşümleri."""
        return np.hstack([np.asarray(X, dtype=float), membership_transforms(mu_k)])

    # ------------------------------------------------------------------ AŞAMA 1
    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y).astype(int)
        self.classes_ = np.array([0, 1])
        n, p = X.shape

        # Adım 1: girdi-çıktı uzayında kümeleme, z_i = (x_i, y_i)
        Z = np.column_stack([X, y]).astype(float)
        self.mean_, self.std_ = Z.mean(axis=0)[:p], Z.std(axis=0)[:p] + 1e-12
        if self.standardize:
            Z = (Z - Z.mean(axis=0)) / (Z.std(axis=0) + 1e-12)
        Clusterer = FuzzyKMeansNoise if self.noise else FuzzyKMeans
        kwargs = {"delta_scale": self.delta_scale} if self.noise else {}
        self.clusterer_ = Clusterer(n_clusters=self.n_clusters, m=self.m,
                                    random_state=self.random_state, **kwargs).fit(Z)
        self.centers_x_ = self.clusterer_.cluster_centers_[:, :p]   # merkezlerin x kısmı
        self.delta_ = getattr(self.clusterer_, "delta_", None)

        # Adım 2: yalnızca girdilerden üyelikler
        U = self.membership(X)
        n_rules = U.shape[1]                    # c iyi küme (+1 gürültü kümesi)

        # Adım 3-4: her küme (gürültü kümesi dahil) için alt örneklem + yerel model
        self.models_, self.subset_sizes_, self.used_alpha_ = [], [], []
        for k in range(n_rules):
            alpha = self.alpha_cut
            idx = np.where(U[:, k] > alpha)[0]
            # Makaledeki ek kural: alt örneklem n/c'den küçükse α-kesim = 0 alınır.
            # (Ek güvenlik: alt örneklemde iki sınıf da bulunmalı.)
            if len(idx) < n / n_rules or len(np.unique(y[idx])) < 2:
                alpha, idx = 0.0, np.arange(n)
            model = clone(self.base_estimator).fit(self._augment(X[idx], U[idx, k]), y[idx])
            self.models_.append(model)
            self.subset_sizes_.append(len(idx))
            self.used_alpha_.append(alpha)

        # Adım 5-7: eğitim verisinde birleşik olasılık ve eşik seçimi
        self.threshold_ = best_threshold(y, self.predict_proba(X)[:, 1]) if self.tune_threshold else 0.5
        return self

    # ------------------------------------------------------------------ AŞAMA 2
    def local_probas(self, X):
        """Her kuralın (kümenin) yerel modelinden gelen P_k,i olasılıkları -> (n, kural sayısı)."""
        X = np.asarray(X, dtype=float)
        U = self.membership(X)
        P = np.column_stack([model.predict_proba(self._augment(X, U[:, k]))[:, 1]
                             for k, model in enumerate(self.models_)])
        return P, U

    def predict_proba(self, X):
        P, U = self.local_probas(X)
        proba = (P * U).sum(axis=1) / U.sum(axis=1)          # Eş. 13
        return np.column_stack([1 - proba, proba])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= self.threshold_).astype(int)


class ThresholdedClassifier(BaseEstimator, ClassifierMixin):
    """
    Geleneksel ML modeli (bulanık kısım yok). Karşılaştırmanın adil olması için aynı
    Adım 7 eşik seçimi isteğe bağlı olarak buna da uygulanabilir.
    """

    def __init__(self, base_estimator, tune_threshold=True):
        self.base_estimator = base_estimator
        self.tune_threshold = tune_threshold

    def fit(self, X, y):
        self.classes_ = np.array([0, 1])
        self.model_ = clone(self.base_estimator).fit(np.asarray(X, dtype=float), y)
        self.threshold_ = best_threshold(np.asarray(y), self.predict_proba(X)[:, 1]) \
            if self.tune_threshold else 0.5
        return self

    def predict_proba(self, X):
        return self.model_.predict_proba(np.asarray(X, dtype=float))

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= self.threshold_).astype(int)
