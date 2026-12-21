#!/bin/bash
# Общая очередь. Без аргументов считает все шаги в порядке приоритета (см. STEP_ORDER в repro/jobs.py).
#   bash repro/run_queue.sh            # все шаги
#   bash repro/run_queue.sh E1 E3      # только эти шаги
#   JOBS=6 bash repro/run_queue.sh     # другое число одновременных прогонов (по умолчанию 10)
# На ночь:
#   nohup caffeinate -i bash repro/run_queue.sh > logs/queue.log 2>&1 &
# Очередь возобновляемая: готовые прогоны (results/runs/<имя>.json) пропускаются.
cd "$(dirname "$0")/.." || exit 1
mkdir -p logs results/runs
# DEVICE=cpu (по умолчанию) или DEVICE=mps. Это две отдельные очереди, они могут идти одновременно:
#   nohup caffeinate -i env DEVICE=mps JOBS=3 bash repro/run_queue.sh > logs/queue_mps.log 2>&1 &
DEVICE="${DEVICE:-cpu}"
# QUEUE=2 позволяет запустить еще одну очередь на том же устройстве (например добавить прогонов на MPS):
#   nohup caffeinate -i env DEVICE=mps QUEUE=2 JOBS=2 bash repro/run_queue.sh > logs/queue_mps2.log 2>&1 &
# Две очереди не возьмут один и тот же прогон: на каждый прогон ставится замок в logs/locks/.
PIDFILE=logs/queue.pid
[ "$DEVICE" = "mps" ] && PIDFILE=logs/queue_mps.pid
[ -n "$QUEUE" ] && PIDFILE="${PIDFILE%.pid}$QUEUE.pid"
if [ -f "$PIDFILE" ] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null; then
  echo "Очередь уже идет (PID $(cat "$PIDFILE")). Остановить: bash repro/stop_queue.sh now"
  exit 1
fi
rm -f repro/STOP
echo $$ > "$PIDFILE"
exec .venv/bin/python -u repro/runner.py "$@" --device "$DEVICE" --jobs "${JOBS:-10}" --threads "${THREADS:-1}"
