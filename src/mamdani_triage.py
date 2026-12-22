"""
Hasar dosyası triyajı için Mamdani bulanık kural sistemi (KENDİ EKLEMEMİZ — makalede yoktur).

Amaç: CBFCN'nin çıktılarını, uzmanın okuyabileceği dilsel kurallarla tek bir
"inceleme önceliği" puanına (0-100) çevirmek. Ders notlarındaki adımların birebir uygulamasıdır:

  1) Bulanıklaştırma : girdiler üçgen (trimf) / yamuk (trapmf) üyelik fonksiyonlarıyla dilsel terimlere
  2) Kural tabanı     : 3 × 3 = 9 kural, "EĞER skor ... VE küme riski ... İSE öncelik ..."
  3) Çıkarım          : VE = min (T-normu), kırpma = min, kuralların birleşimi = max (S-normu)
  4) Berraklaştırma   : alan merkezi (COA)

Girdiler
  skor       : CBFCN dolandırıcılık olasılığı P_i ∈ [0, 1]                      -> düşük / orta / yüksek
  küme riski : dosyanın benzediği kümelerin geçmiş dolandırıcılık oranı
               risk_i = Σ_k μ_k,i · r_k ,  r_k = kümenin (üyelik ağırlıklı) eğitim dolandırıcılık oranı
               Terimler genel orana (≈ %5,9) göre tanımlıdır: düşük < genel oran, yüksek ≥ 2 × genel oran.
Çıkış
  öncelik    : 0-100  -> rutin / ek_belge / uzman_incelemesi

Tasarım notu: İlk sürümde ikinci girdi gürültü kümesi üyeliğiydi; ancak bu veride gürültü kümesi
neredeyse boş kaldığı için o girdiye bağlı kurallar hiç ateşlenmedi. Küme riski de bulanık
kümelemeden gelir ve gerçekten değişen bir büyüklüktür; 9 kuralın tamamı test verisinde ateşlenir.
"""
import numpy as np


def trimf(x, a, b, c):
    """Üçgen üyelik fonksiyonu (a: sol taban, b: tepe, c: sağ taban)."""
    x = np.asarray(x, dtype=float)
    left = (x - a) / (b - a) if b != a else (x >= b).astype(float)
    right = (c - x) / (c - b) if c != b else (x <= b).astype(float)
    return np.clip(np.minimum(left, right), 0, 1)


def trapmf(x, a, b, c, d):
    """Yamuk üyelik fonksiyonu (a-b arası yükselir, b-c arası 1, c-d arası iner)."""
    x = np.asarray(x, dtype=float)
    left = (x - a) / (b - a) if b != a else np.where(x >= a, 1.0, 0.0)
    right = (d - x) / (d - c) if d != c else np.where(x <= d, 1.0, 0.0)
    return np.clip(np.minimum(np.minimum(left, 1), right), 0, 1)


# --- 1) Dilsel terimler (parametreler bizim uzman varsayımımız) ---
SKOR_TERIMLERI = {                       # CBFCN'nin optimize eşiği ≈ 0,1 civarında
    "dusuk":  lambda s: trapmf(s, 0.00, 0.00, 0.05, 0.12),
    "orta":   lambda s: trimf(s, 0.05, 0.15, 0.30),
    "yuksek": lambda s: trapmf(s, 0.20, 0.35, 1.00, 1.00),
}
RISK_TERIMLERI = {                       # genel dolandırıcılık oranı ≈ 0,059
    "dusuk":  lambda r: trapmf(r, 0.000, 0.000, 0.055, 0.060),
    "orta":   lambda r: trimf(r, 0.055, 0.060, 0.120),
    "yuksek": lambda r: trapmf(r, 0.060, 0.120, 1.000, 1.000),
}
ONCELIK_EVRENI = np.linspace(0, 100, 501)
ONCELIK_TERIMLERI = {
    "rutin":            trapmf(ONCELIK_EVRENI, 0, 0, 20, 40),
    "ek_belge":         trimf(ONCELIK_EVRENI, 25, 50, 75),
    "uzman_incelemesi": trapmf(ONCELIK_EVRENI, 60, 80, 100, 100),
}

# --- 2) Kural tabanı: (skor terimi, risk terimi) -> öncelik terimi  [3 × 3 = 9 kural] ---
KURALLAR = [
    ("dusuk",  "dusuk",  "rutin"),             # K1
    ("dusuk",  "orta",   "rutin"),             # K2
    ("dusuk",  "yuksek", "ek_belge"),          # K3: skor düşük ama riskli gruba benziyor
    ("orta",   "dusuk",  "ek_belge"),          # K4
    ("orta",   "orta",   "ek_belge"),          # K5
    ("orta",   "yuksek", "uzman_incelemesi"),  # K6
    ("yuksek", "dusuk",  "uzman_incelemesi"),  # K7
    ("yuksek", "orta",   "uzman_incelemesi"),  # K8
    ("yuksek", "yuksek", "uzman_incelemesi"),  # K9
]


def kume_oranlari(U_train, y_train):
    """Her kümenin üyelik ağırlıklı dolandırıcılık oranı r_k (gürültü kümesi dahil)."""
    U_train = np.asarray(U_train)
    return (U_train * np.asarray(y_train)[:, None]).sum(axis=0) / U_train.sum(axis=0)


def kume_riski(U, oranlar):
    """risk_i = Σ_k μ_k,i · r_k  (dosyanın benzediği grupların geçmiş dolandırıcılık oranı)."""
    return np.asarray(U) @ np.asarray(oranlar)


def bulaniklastir(skor, risk):
    """Adım 1: her girdinin her dilsel terime üyelik derecesi."""
    return ({t: float(f(skor)) for t, f in SKOR_TERIMLERI.items()},
            {t: float(f(risk)) for t, f in RISK_TERIMLERI.items()})


def infer(skor, risk, return_details=False):
    """Tek bir dosya için Mamdani çıkarımı -> öncelik puanı (COA)."""
    mu_s, mu_r = bulaniklastir(skor, risk)
    aggregated = np.zeros_like(ONCELIK_EVRENI)
    firing = []
    for s_term, r_term, out_term in KURALLAR:
        w = min(mu_s[s_term], mu_r[r_term])                            # VE = min (T-normu)
        firing.append(w)
        clipped = np.minimum(w, ONCELIK_TERIMLERI[out_term])           # kırpma (min)
        aggregated = np.maximum(aggregated, clipped)                   # birleşim (max, S-normu)
    if aggregated.sum() == 0:
        score = 0.0
    else:
        score = float((ONCELIK_EVRENI * aggregated).sum() / aggregated.sum())   # alan merkezi (COA)
    if return_details:
        return score, np.array(firing), aggregated
    return score


def priority_label(score):
    """Berrak puanı en yüksek üyelikli dilsel terime geri çevirir."""
    idx = np.abs(ONCELIK_EVRENI - score).argmin()
    return max(ONCELIK_TERIMLERI, key=lambda t: ONCELIK_TERIMLERI[t][idx])


def infer_many(skorlar, riskler):
    return np.array([infer(s, r) for s, r in zip(skorlar, riskler)])


def ateslenme_matrisi(skorlar, riskler):
    """Her dosya için 9 kuralın ateşleme dereceleri -> (n, 9)."""
    return np.array([infer(s, r, return_details=True)[1] for s, r in zip(skorlar, riskler)])
