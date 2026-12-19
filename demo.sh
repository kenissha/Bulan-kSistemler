#!/usr/bin/env bash
# Sınıf içi canlı demo (~30 sn):  bash demo.sh
cd "$(dirname "$0")"
[ -d .venv ] || { echo "Önce: bash kurulum.sh"; exit 1; }
source .venv/bin/activate
python src/demo.py
