#!/bin/bash
# Шаг E3: iTransformer без нормализации (use_norm 0), ETTh1, 3 сида
# Список прогонов этого шага: python3 repro/jobs.py E3
exec bash "$(dirname "$0")/run_queue.sh" E3
