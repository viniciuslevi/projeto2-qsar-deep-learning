#!/bin/bash
# Etapa 1 + etapa 2 em sequência, sob lock exclusivo.
# O lock impede que dois pipelines rodem juntos e disputem a GPU — disputa que
# causa estouro de memória e falhas em cascata.
cd "$(dirname "$0")" || exit 1
exec 9> exp/pipeline.lock
if ! flock -n 9; then
  echo "[pipeline] já existe um em execução; saindo em $(date)" >> exp/pipeline.log
  exit 0
fi
cd src || exit 1
export TF_CPP_MIN_LOG_LEVEL=3
PY=../.venv/bin/python
{
  echo "=== início: $(date)"
  $PY -u run_all.py
  echo "=== etapa 1 concluída: $(date)"
  $PY -u run_stage2.py
  echo "=== etapa 2 concluída: $(date)"
} >> ../exp/pipeline.log 2>&1
touch ../exp/PIPELINE_DONE
