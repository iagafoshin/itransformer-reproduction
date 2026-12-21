#!/bin/bash
# Шаг E8: ETTm1: iTransformer, DLinear, PatchTST, RLinear (очередь MPS, 6 прогонов одновременно)
# Список прогонов этого шага: python3 repro/jobs.py E8
exec env DEVICE=mps JOBS="${JOBS:-6}" bash "$(dirname "$0")/run_queue.sh" E8
