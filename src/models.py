"""
Temel (base) makine öğrenmesi modelleri — tek bir yerde tanımlanır.

Hiperparametreler makale Tablo 5'teki ortalama değerlere yakın SABİT değerlerdir
(basitleştirme: makale her bölmede ve her kümede ızgara araması yapıyor).

macOS notu: XGBoost ve LightGBM, OpenMP kütüphanesine (libomp) ihtiyaç duyar.
`brew install libomp` yapılmamışsa bu kütüphaneler içe aktarılırken hata verir.
Kodun yine de çalışması için böyle bir durumda scikit-learn'ün kendi boosting modeli
(HistGradientBoostingClassifier) aynı ayarlarla yedek olarak kullanılır ve uyarı basılır.
"""
import warnings

from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

try:
    from xgboost import XGBClassifier
except Exception as e:  # macOS'ta libomp yoksa
    XGBClassifier = None
    warnings.warn(f"xgboost yüklenemedi ({type(e).__name__}); yerine HistGradientBoosting kullanılacak. "
                  "macOS'ta çözüm: brew install libomp")
try:
    from lightgbm import LGBMClassifier
except Exception as e:
    LGBMClassifier = None
    warnings.warn(f"lightgbm yüklenemedi ({type(e).__name__}); yerine HistGradientBoosting kullanılacak. "
                  "macOS'ta çözüm: brew install libomp")
try:
    from catboost import CatBoostClassifier
except Exception as e:
    CatBoostClassifier = None
    warnings.warn(f"catboost yüklenemedi ({type(e).__name__}); yerine HistGradientBoosting kullanılacak.")


def _fallback_boosting(seed, depth):
    return HistGradientBoostingClassifier(max_iter=20, max_depth=depth, learning_rate=0.3, random_state=seed)


def base_models(seed=0):
    """6 temel model: LR, DT, RF, XGB, LGBM, CB (makale Tablo 5'e yakın)."""
    return {
        "LR": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
        # rpart cp≈3e-3 × kök Gini (≈0,11) ≈ 3e-4 -> sklearn ccp_alpha karşılığı
        "DT": DecisionTreeClassifier(max_depth=15, min_samples_split=4, ccp_alpha=3e-4, random_state=seed),
        "RF": RandomForestClassifier(n_estimators=20, max_depth=6, max_features="sqrt", random_state=seed),
        "XGB": XGBClassifier(n_estimators=20, max_depth=6, learning_rate=0.3, gamma=1, verbosity=0,
                             random_state=seed) if XGBClassifier else _fallback_boosting(seed, 6),
        "LGBM": LGBMClassifier(n_estimators=20, max_depth=6, learning_rate=0.3, verbose=-1,
                               random_state=seed) if LGBMClassifier else _fallback_boosting(seed, 6),
        "CB": CatBoostClassifier(iterations=20, depth=3, verbose=0, random_seed=seed, thread_count=2,
                                 allow_writing_files=False) if CatBoostClassifier else _fallback_boosting(seed, 3),
    }
