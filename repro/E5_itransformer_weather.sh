#!/bin/bash
# Шаг E5: iTransformer, Weather, вход 96, 3 сида (очередь MPS, 6 прогонов одновременно)
# Список прогонов этого шага: python3 repro/jobs.py E5
exec env DEVICE=mps JOBS="${JOBS:-6}" bash "$(dirname "$0")/run_queue.sh" E5
