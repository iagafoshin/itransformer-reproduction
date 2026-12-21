#!/bin/bash
# Шаг E1: iTransformer, ETTh1, вход 96, 3 сида (ядро)
# Список прогонов этого шага: python3 repro/jobs.py E1
exec bash "$(dirname "$0")/run_queue.sh" E1
