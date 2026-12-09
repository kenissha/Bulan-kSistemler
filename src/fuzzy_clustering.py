"""
Bulanık kümeleme algoritmaları (yalnızca numpy ile, kütüphanesiz).

İçerik
------
FuzzyKMeans       : Klasik Bulanık C-Ortalamalar / Fuzzy k-Means (Bezdek, 1981)
FuzzyKMeansNoise  : Gürültü kümeli Bulanık k-Ortalamalar (Davé, 1991) -> makaledeki "FKMN"
fuzzy_silhouette  : Bulanık siluet indeksi (Campello & Hruschka, 2006) -> küme sayısı seçimi

Notasyon (ders notlarıyla aynı mantık)
--------------------------------------
n : örnek (hasar dosyası) sayısı,  c : küme sayısı,  m : bulanıklaştırıcı üs (m > 1)
X : (n, p) veri matrisi,  V : (c, p) küme merkezleri (prototipler)
U : (n, c) üyelik matrisi, u_ik = i. dosyanın k. kümeye üyelik derecesi, u_ik ∈ [0, 1]
d²_ik = ||x_i - v_k||²  (Öklid uzaklığının karesi)

Amaç fonksiyonu:  J = Σ_i Σ_k (u_ik)^m · d²_ik     (en küçüklenir)
Kısıt          :  Σ_k u_ik = 1   (her dosyanın toplam üyeliği 1)
"""
import numpy as np

EPS = 1e-12  # sıfıra bölmeyi önlemek için küçük sabit


def squared_distances(X, V):
    """Her örnek ile her merkez arasındaki Öklid uzaklığının karesi -> (n, c) matris."""
    # ||x - v||² = ||x||² - 2 x·v + ||v||²  (döngüsüz, hızlı hesap)
    d2 = (X ** 2).sum(axis=1)[:, None] - 2 * X @ V.T + (V ** 2).sum(axis=1)[None, :]
    return np.maximum(d2, EPS)  # sayısal hata ile negatif/sıfır çıkmasın


def memberships_from_distances(D2, m):
    """
    Uzaklıklardan üyelik derecelerini hesaplar (FCM üyelik güncelleme formülü):

        u_ik = 1 / Σ_j ( d²_ik / d²_jk )^(1/(m-1))

    Bu ifade şuna eşdeğerdir:  u_ik = w_ik / Σ_j w_ij ,  w_ik = (d²_ik)^(-1/(m-1))
    Yani bir merkeze ne kadar yakınsa ağırlık o kadar büyük; satır toplamı 1'e normalize.
    Gürültü kümesi varsa D2'nin son sütunu δ² olarak gelir; formül aynen geçerlidir.
    """
    # Sayısal kararlılık: m 1'e yaklaştıkça üs (-1/(m-1)) büyür ve d² ^ üs taşabilir.
    # Her satırı en küçük uzaklığına bölmek oranları değiştirmez, değerleri (0, 1] aralığında tutar.
    R = D2 / D2.min(axis=1, keepdims=True)
    W = R ** (-1.0 / (m - 1.0))
    return W / W.sum(axis=1, keepdims=True)


class FuzzyKMeans:
    """
    Klasik Bulanık k-Ortalamalar (FCM / FKM).

    Algoritma (ders notlarındaki iteratif yapı):
      1) Merkezleri başlat
      2) Uzaklıkları hesapla -> üyelikleri güncelle
      3) Merkezleri üyeliklerle ağırlıklı ortalama olarak güncelle:
             v_k = Σ_i (u_ik)^m x_i / Σ_i (u_ik)^m
      4) Üyelikler artık değişmiyorsa (tol) dur, değilse 2'ye dön.
    """

    def __init__(self, n_clusters=3, m=2.0, max_iter=300, tol=1e-5, n_init=5, random_state=0):
        self.n_clusters = n_clusters
        self.m = m
        self.max_iter = max_iter
        self.tol = tol
        self.n_init = n_init            # farklı başlangıçlarla tekrar; en düşük J seçilir
        self.random_state = random_state

    # --- alt sınıfın (gürültü kümeli versiyon) değiştireceği tek yer bu fonksiyon ---
    def _membership(self, D2):
        return memberships_from_distances(D2, self.m)

    def _init_centers(self, X, rng):
        """k-means++ benzeri başlangıç: merkezleri birbirinden uzak örneklerden seç."""
        centers = [X[rng.integers(len(X))]]
        for _ in range(1, self.n_clusters):
            d2 = squared_distances(X, np.array(centers)).min(axis=1)
            centers.append(X[rng.choice(len(X), p=d2 / d2.sum())])
        return np.array(centers)

    def _single_run(self, X, rng):
        V = self._init_centers(X, rng)
        U = self._membership(squared_distances(X, V))
        for it in range(self.max_iter):
            Um = U[:, : self.n_clusters] ** self.m          # gürültü sütunu merkez hesabına girmez
            V = (Um.T @ X) / (Um.sum(axis=0)[:, None] + EPS)  # merkez güncelleme
            U_new = self._membership(squared_distances(X, V))
            shift = np.abs(U_new - U).max()
            U = U_new
            if shift < self.tol:
                break
        J = self._objective(X, V, U)
        return V, U, J, it + 1

    def _objective(self, X, V, U):
        D2 = squared_distances(X, V)
        J = ((U[:, : self.n_clusters] ** self.m) * D2).sum()
        return J

    def fit(self, X):
        X = np.asarray(X, dtype=float)
        rng = np.random.default_rng(self.random_state)
        best = None
        for _ in range(self.n_init):
            V, U, J, n_iter = self._single_run(X, rng)
            if best is None or J < best[2]:
                best = (V, U, J, n_iter)
        self.cluster_centers_, self.u_, self.objective_, self.n_iter_ = best
        return self

    def predict_membership(self, X):
        """Eğitimde bulunan merkezleri SABİT tutarak yeni dosyaların üyeliklerini hesaplar."""
        X = np.asarray(X, dtype=float)
        return self._membership(squared_distances(X, self.cluster_centers_))

    def predict(self, X):
        """Sert (crisp) etiket: en yüksek üyelik derecesine sahip küme."""
        return self.predict_membership(X).argmax(axis=1)


class FuzzyKMeansNoise(FuzzyKMeans):
    """
    Gürültü kümeli Bulanık k-Ortalamalar (Noise Clustering, Davé 1991) — makaledeki FKMN.

    Fikir: c gerçek kümeye ek olarak (c+1). bir "gürültü kümesi" eklenir. Bu kümenin
    merkezi yoktur; HER örneğe olan uzaklığı sabit δ (delta) kabul edilir.
      - Bir dosya tüm gerçek merkezlere δ'dan uzaksa üyeliğinin çoğu gürültü kümesine gider.
      - Böylece aykırı dosyalar gerçek merkezleri kendine doğru çekemez (sağlam kümeleme).

    Üyelikler (gürültü sütunu dahil satır toplamı yine 1):
        u_ik     = 1 / [ Σ_j (d²_ik/d²_jk)^(1/(m-1)) + (d²_ik/δ²)^(1/(m-1)) ]
        u_i,gür  = 1 - Σ_k u_ik

    δ seçimi: R 'fclust' paketindeki FKM.noise'un varsayılanını izliyoruz:
        δ = delta_scale × (önce koşulan klasik FKM'de örnek-merkez Öklid uzaklıklarının ortalaması)
    delta_scale küçüldükçe gürültü kümesi daha "açgözlü" olur.
    """

    def __init__(self, n_clusters=3, m=2.0, delta=None, delta_scale=1.0, max_iter=300,
                 tol=1e-5, n_init=5, random_state=0):
        super().__init__(n_clusters, m, max_iter, tol, n_init, random_state)
        self.delta = delta
        self.delta_scale = delta_scale

    def _membership(self, D2):
        # Gürültü kümesine uzaklık her satır için δ² -> D2'ye ek sütun olarak eklenir
        noise_col = np.full((D2.shape[0], 1), self.delta_ ** 2)
        return memberships_from_distances(np.hstack([D2, noise_col]), self.m)

    def fit(self, X):
        X = np.asarray(X, dtype=float)
        if self.delta is None:
            fkm = FuzzyKMeans(self.n_clusters, self.m, self.max_iter, self.tol,
                              self.n_init, self.random_state).fit(X)
            mean_dist = np.sqrt(squared_distances(X, fkm.cluster_centers_)).mean()
            self.delta_ = self.delta_scale * mean_dist
        else:
            self.delta_ = float(self.delta)
        return super().fit(X)

    def _objective(self, X, V, U):
        # Davé amaç fonksiyonu: gerçek kümeler + gürültü kümesi terimi (u_i,gür^m · δ²)
        J = super()._objective(X, V, U)
        return J + ((U[:, -1] ** self.m) * self.delta_ ** 2).sum()

    def predict(self, X):
        """Sert etiket; gürültü kümesi c numarasıyla (son indeks) döner."""
        return self.predict_membership(X).argmax(axis=1)


def fuzzy_silhouette(X, U, alpha=1.0, sample_size=3000, random_state=0):
    """
    Bulanık siluet indeksi (Campello & Hruschka, 2006). fclust paketinde SIL.F.
    Klasik siluet değerlerini, örneğin en büyük iki üyeliği arasındaki farkla ağırlıklandırır:
        SIL.F = Σ (u_p - u_q)^α · s_i / Σ (u_p - u_q)^α
    Büyük değer = daha iyi ayrışmış kümeler. Uzaklık matrisi n² büyüdüğünden alt örnekleme yapılır.
    """
    from sklearn.metrics import silhouette_samples

    rng = np.random.default_rng(random_state)
    idx = rng.choice(len(X), size=min(sample_size, len(X)), replace=False)
    Xs, Us = np.asarray(X)[idx], U[idx]
    labels = Us.argmax(axis=1)
    if len(np.unique(labels)) < 2:
        return np.nan
    s = silhouette_samples(Xs, labels)
    top2 = np.sort(Us, axis=1)[:, -2:]
    w = (top2[:, 1] - top2[:, 0]) ** alpha
    return float((w * s).sum() / (w.sum() + EPS))
