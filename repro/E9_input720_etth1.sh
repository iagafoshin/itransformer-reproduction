#!/bin/bash
# Шаг E9: вход 720 на ETTh1 (очередь MPS, 6 прогонов одновременно)
# Список прогонов этого шага: python3 repro/jobs.py E9
exec env DEVICE=mps JOBS="${JOBS:-6}" bash "$(dirname "$0")/run_queue.sh" E9
