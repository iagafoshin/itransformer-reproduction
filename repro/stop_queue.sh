#!/bin/bash
# Останавливает очередь.
#   bash repro/stop_queue.sh          # мягко: идущие прогоны досчитаются, новые не начнутся
#   bash repro/stop_queue.sh now      # сразу: убить очередь и идущие прогоны (они пересчитаются при следующем запуске)
cd "$(dirname "$0")/.." || exit 1
if [ "$1" != "now" ]; then
  touch repro/STOP
  echo "Создан repro/STOP: новые прогоны не начнутся. Идущие досчитаются."
  exit 0
fi
for PIDFILE in logs/queue*.pid; do
  [ -f "$PIDFILE" ] || continue
  PID=$(cat "$PIDFILE")
  kill -0 "$PID" 2>/dev/null || continue
  KIDS=$(pgrep -P "$PID")
  kill "$PID" 2>/dev/null
  [ -n "$KIDS" ] && kill $KIDS 2>/dev/null
  echo "Остановлено: очередь $PID ($PIDFILE), прогоны:" $KIDS
done
