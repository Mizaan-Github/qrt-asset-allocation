#!/bin/bash
# Dossiers attendus : donnees/ (X_test, sample_submission, CSV v42 v43 v44), archive/ (QRT_FABLE_5_2_REPRISE_1.zip décompressé),
# qlib_bin/ (release chenditc/investment_data), marcap/ (facultatif, Corée)
set -e; cd "$(dirname "$0")"; mkdir -p cache out; export PYTHONPATH=src
python3 src/build_cn.py "${QLIB:-qlib_bin}" "${QRT_CACHE:-cache}"
python3 src/predict.py 4
if ls "${MARCAP:-marcap}"/marcap-* >/dev/null 2>&1; then python3 src/build_kr.py "${MARCAP:-marcap}" "${QRT_CACHE:-cache}"; python3 src/predict.py 3; fi
python3 src/assemble.py
