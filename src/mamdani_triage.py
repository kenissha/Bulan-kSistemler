"""
Tahkim / hasar süreci için Mamdani bulanık triyaj (KENDİ EKLEMEMİZ — makalede yoktur).

Amaç: CBFCN'nin iki çıktısını, uzmanın anlayacağı dilsel kurallarla tek bir
"inceleme önceliği" puanına (0-100) çevirmek. Ders notlarındaki adımların birebir uygulamasıdır:

  1) Bulanıklaştırma  : girdiler üçgen (trimf) / yamuk (trapmf) üyelik fonksiyonlarıyla dilsel terimlere
  2) Kural tabanı      : EĞER ... VE ... İSE ...   (VE = min, T-normu)
  3) Çıkarım           : Mamdani kırpma (min) + kuralların birleşimi (max, S-normu)
  4) Berraklaştırma    : Alan merkezi (COA / centroid)

Girdiler
  skor  : CBFCN dolandırıcılık olasılığı P_i ∈ [0, 1]            -> düşük / orta / yüksek
  gurultu: gürültü kümesi üyeliği μ_gür ∈ [0, 1] ("tipik dosyalara benzemiyor") -> düşük / yüksek
Çıkış
  oncelik: 0-100  -> rutin / ek_belge / uzman_incelemesi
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


# --- 1) Dilsel terimler (parametreler bizim uzman varsayımımız; eşik ~0.1 civarı CBFCN çıktısına göre) ---
SKOR_TERIMLERI = {
    "dusuk":  lambda s: trapmf(s, 0.00, 0.00, 0.05, 0.12),
    "orta":   lambda s: trimf(s, 0.05, 0.15, 0.30),
    "yuksek": lambda s: trapmf(s, 0.20, 0.35, 1.00, 1.00),
}
GURULTU_TERIMLERI = {
    "dusuk":  lambda g: trapmf(g, 0.00, 0.00, 0.10, 0.30),
    "yuksek": lambda g: trapmf(g, 0.10, 0.30, 1.00, 1.00),
}
ONCELIK_EVRENI = np.linspace(0, 100, 501)
ONCELIK_TERIMLERI = {
    "rutin":            trapmf(ONCELIK_EVRENI, 0, 0, 20, 40),
    "ek_belge":         trimf(ONCELIK_EVRENI, 25, 50, 75),
    "uzman_incelemesi": trapmf(ONCELIK_EVRENI, 60, 80, 100, 100),
}

# --- 2) Kural tabanı: (skor terimi, gürültü terimi) -> öncelik terimi ---
KURALLAR = [
    ("dusuk",  "dusuk",  "rutin"),             # K1: düşük skor, tipik dosya      -> rutin ödeme
    ("dusuk",  "yuksek", "ek_belge"),          # K2: düşük skor ama sıra dışı      -> ek belge iste
    ("orta",   "dusuk",  "ek_belge"),          # K3: orta skor, tipik dosya        -> ek belge iste
    ("orta",   "yuksek", "uzman_incelemesi"),  # K4: orta skor + sıra dışı         -> uzmana gönder
    ("yuksek", "dusuk",  "uzman_incelemesi"),  # K5: yüksek skor                   -> uzmana gönder
    ("yuksek", "yuksek", "uzman_incelemesi"),  # K6: yüksek skor + sıra dışı       -> uzmana gönder
]


def infer(skor, gurultu, return_details=False):
    """Tek bir dosya için Mamdani çıkarımı -> öncelik puanı (COA)."""
    aggregated = np.zeros_like(ONCELIK_EVRENI)
    firing = []
    for s_term, g_term, out_term in KURALLAR:
        w = min(float(SKOR_TERIMLERI[s_term](skor)), float(GURULTU_TERIMLERI[g_term](gurultu)))  # VE = min
        firing.append(w)
        clipped = np.minimum(w, ONCELIK_TERIMLERI[out_term])        # kırpma (min)
        aggregated = np.maximum(aggregated, clipped)                 # birleşim (max)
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


def infer_many(skorlar, gurultular):
    return np.array([infer(s, g) for s, g in zip(skorlar, gurultular)])
