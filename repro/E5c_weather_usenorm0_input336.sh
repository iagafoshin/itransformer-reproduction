#!/bin/bash
# Шаг E5c: Weather: iTransformer use_norm 0 и вход 336 (очередь MPS, 6 прогонов одновременно)
# Список прогонов этого шага: python3 repro/jobs.py E5c
exec env DEVICE=mps JOBS="${JOBS:-2}" bash "$(dirname "$0")/run_queue.sh" E5c
