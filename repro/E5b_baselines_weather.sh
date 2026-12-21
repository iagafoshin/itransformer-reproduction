#!/bin/bash
# Шаг E5b: DLinear, PatchTST, RLinear на Weather, вход 96 (очередь MPS, 6 прогонов одновременно)
# Список прогонов этого шага: python3 repro/jobs.py E5b
exec env DEVICE=mps JOBS="${JOBS:-2}" bash "$(dirname "$0")/run_queue.sh" E5b
