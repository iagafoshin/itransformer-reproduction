#!/bin/bash
# Шаг E4: DLinear и PatchTST из TSLib, ETTh1, вход 96, 3 сида
# Список прогонов этого шага: python3 repro/jobs.py E4
exec bash "$(dirname "$0")/run_queue.sh" E4
