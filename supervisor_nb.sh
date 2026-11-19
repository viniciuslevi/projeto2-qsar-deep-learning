#!/bin/bash
# Mantém a execução dos notebooks viva até concluir.
cd "$(dirname "$0")" || exit 1
while true; do
  [ -f exp/NOTEBOOKS_DONE ] && { echo "[supervisor-nb] concluído $(date)" >> exp/supervisor.log; break; }
  if ! pgrep -f "nbconvert" > /dev/null; then
    echo "[supervisor-nb] relançando $(date)" >> exp/supervisor.log
    setsid nohup ./run_notebooks.sh >> exp/notebooks.log 2>&1 < /dev/null &
    sleep 60
  fi
  sleep 120
done
