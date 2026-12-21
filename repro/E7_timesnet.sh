#!/bin/bash
# Шаг E7: TimesNet на ETTh1 (очередь MPS, 6 прогонов одновременно). ETTm1 и Weather идут отдельным шагом E7b
# Список прогонов этого шага: python3 repro/jobs.py E7
exec env DEVICE=mps JOBS="${JOBS:-6}" bash "$(dirname "$0")/run_queue.sh" E7
