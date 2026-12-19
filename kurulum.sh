#!/usr/bin/env bash
# macOS / Linux kurulumu. Terminal'de proje klasöründe:  bash kurulum.sh
set -e
cd "$(dirname "$0")"
echo "=== Bulanık Sistemler - CBFCN ödevi: kurulum ==="

# 1) Python 3.10+ seç (3.12 / 3.11 öncelikli: tüm paketlerin hazır sürümü var)
PY=""
for c in python3.12 python3.11 python3.13 python3.10 python3; do
  if command -v "$c" >/dev/null 2>&1 && "$c" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)'; then
    PY="$c"; break
  fi
done
if [ -z "$PY" ]; then
  echo "[HATA] Python 3.10+ bulunamadı. https://www.python.org/downloads/macos/ adresinden Python 3.12 kurun."
  exit 1
fi
echo "Python: $($PY --version)"

# 2) macOS: XGBoost ve LightGBM için OpenMP (libomp) gerekir
if [ "$(uname)" = "Darwin" ]; then
  if command -v brew >/dev/null 2>&1; then
    brew list libomp >/dev/null 2>&1 || brew install libomp
  else
    echo "[UYARI] Homebrew bulunamadı, libomp kurulamadı."
    echo "        Kod yine çalışır: XGBoost/LightGBM yerine scikit-learn yedek modeli kullanılır."
    echo "        Birebir sonuç için: https://brew.sh kurup 'brew install libomp' çalıştırın."
  fi
fi

# 3) Sanal ortam (.venv) ve paketler
[ -d .venv ] || "$PY" -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
if ! pip install -r requirements.txt; then
  echo "[UYARI] Toplu kurulum başarısız; catboost olmadan tekrar deneniyor (kod yedek modelle çalışır)."
  grep -v -i catboost requirements.txt > .req_tmp.txt
  pip install -r .req_tmp.txt
  rm -f .req_tmp.txt
fi
python -m ipykernel install --user --name cbfcn-odev --display-name "Python (CBFCN odev)"

# 4) Kontrol
python -c "import sys; sys.path.insert(0, 'src'); import models, cbfcn, fuzzy_clustering, mamdani_triage; print('Modüller tamam:', {k: type(v).__name__ for k, v in models.base_models().items()})"
echo "=== Kurulum tamam ==="
echo "Canlı demo (~30 sn) : bash demo.sh"
echo "Notebook            : bash notebook_ac.sh"
