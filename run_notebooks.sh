#!/bin/bash
# Executa os notebooks que ainda não produziram resultados (retomável).
cd "$(dirname "$0")" || exit 1
exec 9> exp/notebooks.lock
flock -n 9 || { echo "[notebooks] já em execução"; exit 0; }
cd notebooks || exit 1
export TF_CPP_MIN_LOG_LEVEL=3
declare -A DS=( [01_bace_c]=bace_c [02_bbbp]=bbbp [03_toxicidade]=toxicidade )
for nb in 01_bace_c 02_bbbp 03_toxicidade; do
  if [ -f "../results/notebook_${DS[$nb]}.json" ]; then
    echo "=== pulando $nb (já executado)"; continue
  fi
  echo "=== executando $nb: $(date)"
  ../.venv/bin/jupyter nbconvert --to notebook --execute --inplace \
      --ExecutePreprocessor.timeout=9000 "$nb.ipynb" && echo "ok $nb" || echo "FALHOU $nb"
done
touch ../exp/NOTEBOOKS_DONE
echo "=== fim: $(date)"
