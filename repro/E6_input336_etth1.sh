#!/bin/bash
# Шаг E6: вход 336 на ETTh1: iTransformer, DLinear, PatchTST, RLinear (очередь MPS, 6 прогонов одновременно)
# Список прогонов этого шага: python3 repro/jobs.py E6
exec env DEVICE=mps JOBS="${JOBS:-6}" bash "$(dirname "$0")/run_queue.sh" E6
