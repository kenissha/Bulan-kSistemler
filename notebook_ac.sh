#!/usr/bin/env bash
# Notebook'u açar:  bash notebook_ac.sh
cd "$(dirname "$0")"
[ -d .venv ] || { echo "Önce: bash kurulum.sh"; exit 1; }
source .venv/bin/activate
jupyter notebook notebooks/cbfcn_sigorta_dolandiricilik.ipynb
