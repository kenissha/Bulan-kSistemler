#!/usr/bin/env bash
# macOS / Linux kurulumu
set -e
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python -m ipykernel install --user --name cbfcn-odev --display-name "Python (CBFCN odev)"
echo "Kurulum tamam. Notebook: source .venv/bin/activate && jupyter notebook notebooks/cbfcn_sigorta_dolandiricilik.ipynb"
