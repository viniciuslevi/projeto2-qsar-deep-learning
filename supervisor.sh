#!/bin/bash
# Mantém o pipeline vivo: se ele morrer antes de concluir, religa.
# Como cada treino roda em subprocesso isolado e cada execução concluída é
# pulada na retomada, religar nunca refaz trabalho já feito.
cd "$(dirname "$0")" || exit 1
while true; do
  if [ -f exp/PIPELINE_DONE ]; then
    echo "[supervisor] pipeline concluído em $(date)" >> exp/supervisor.log
    break
  fi
  if ! pgrep -f "run_all.py|run_stage2.py" > /dev/null; then
    echo "[supervisor] pipeline parado — religando em $(date)" >> exp/supervisor.log
    setsid nohup ./run_pipeline.sh > /dev/null 2>&1 < /dev/null &
    sleep 60
  fi
  sleep 120
done
