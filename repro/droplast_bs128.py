"""Проверка drop_last для PatchTST при тестовом батче 128 (с таким батчем он учится в скриптах TSLib).

Обучения нет: берем готовые чекпоинты прогонов PatchTST со входом 96 (шаги E4, E8, E5b)
и запускаем только тест с --test_batch_size 128 --test_drop_last 1.
Результат: results/droplast_bs128.csv, логи: logs/droplast_bs128/.

Запуск: .venv/bin/python repro/droplast_bs128.py
"""
import csv
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import jobs as jobs_mod
import runner

OUT = os.path.join(runner.ROOT, 'results', 'droplast_bs128.csv')
LOGS = os.path.join(runner.ROOT, 'logs', 'droplast_bs128')
BATCH = 128


def main():
    os.makedirs(LOGS, exist_ok=True)
    todo = [j for j in jobs_mod.select(['E4', 'E8', 'E5b']) if j['model'] == 'PatchTST']
    rows = []
    for job in todo:
        main_res = json.load(open(runner.result_path(job)))
        log = os.path.join(LOGS, job['name'] + '.log')
        argv = list(job['argv'])
        argv[argv.index('--is_training') + 1] = '0'
        argv += ['--test_batch_size', str(BATCH), '--test_drop_last', '1']
        rc, sec = runner.run_cmd(job, argv, log, threads=1)
        mets, text = runner.last_metrics(log)
        if rc != 0 or not mets:
            print('УПАЛ', job['name'], flush=True)
            continue
        mse, mae = mets[-1]
        shapes = re.findall(r'^test shape: \((\d+),', text, re.M)
        n = int(shapes[-1]) if shapes else None
        # большие массивы прогнозов не храним
        setting = runner.setting_dirs(job, text)
        if setting:
            for fn in ('pred.npy', 'true.npy'):
                p = os.path.join(runner.ROOT, job['code'], 'results', setting, fn)
                if os.path.exists(p):
                    os.remove(p)
        rows.append(dict(name=job['name'], data=job['data'], pred_len=job['pred_len'], seed=job['seed'],
                         device=job['device'], n_test=main_res['n_test'], mse=main_res['mse'], mae=main_res['mae'],
                         n_test_bs128_drop=n, mse_bs128_drop=mse, mae_bs128_drop=mae))
        print('%s: все окна %d, mse %.6f | батч 128 с drop_last %s, mse %.6f' % (
            job['name'], main_res['n_test'], main_res['mse'], n, mse), flush=True)
        with open(OUT, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)


if __name__ == '__main__':
    main()
