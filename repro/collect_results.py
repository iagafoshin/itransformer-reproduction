"""Собирает results/runs/*.json в таблицы. Работает на частично готовых результатах.

  python3 repro/collect_results.py

Пишет:
  results/all_runs.csv   - одна строка на прогон
  results/summary.csv    - среднее и std по сидам для каждой конфигурации и горизонта (и Avg по 4 горизонтам)
  results/tables.md      - таблицы для отчета

std - выборочное стандартное отклонение по сидам (ddof=1). При одном сиде std не считается.
Avg - среднее по 4 горизонтам внутри одного сида, потом среднее и std по сидам (только сиды, где есть все 4 горизонта).
Числа статьи - Table 10 (repro/paper_table10.py), там 3 знака после запятой.
Критерий из PREREG по средней MSE: отклонение до 2% - воспроизвелось, 2-5% - частично, больше 5% - не воспроизвелось.
"""
import csv
import glob
import json
import os
import statistics
import sys
import time
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import jobs as jobs_mod
from paper_table10 import table10

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, 'results')
HORIZONS = [96, 192, 336, 720]
CHECK_STEPS = ('EM', 'EM2', 'EC', 'EC2')  # проверочные прогоны, в основные таблицы не идут
PAPER = table10()


def load_runs(folder='runs'):
    runs = []
    for p in sorted(glob.glob(os.path.join(RES, folder, '*.json'))):
        r = json.load(open(p))
        r['file'] = os.path.relpath(p, ROOT)
        # база для ΔMSE drop_last: у TSLib тест на всех окнах с тем же батчем 32, у iTransformer обычный тест (батч 1)
        r['mse_dropbase'] = r.get('mse_bs32_nodrop') if r.get('mse_bs32_nodrop') is not None else r.get('mse')
        runs.append(r)
    return runs


def mean_std(xs):
    xs = [x for x in xs if x is not None]
    if not xs:
        return None, None
    return statistics.mean(xs), (statistics.stdev(xs) if len(xs) > 1 else None)


def f4(x):
    return '-' if x is None else '%.4f' % x


def pm(m, s):
    if m is None:
        return '-'
    return '%.4f ± %.4f' % (m, s) if s is not None else '%.4f (1 сид)' % m


def pct(a, b):
    return None if a is None or b in (None, 0) else 100.0 * (a - b) / b


def fp(x):
    return '-' if x is None else '%+.2f%%' % x


def verdict(dev):
    if dev is None:
        return '-'
    d = abs(dev)
    return 'воспроизвелось' if d <= 2 else ('частично' if d <= 5 else 'не воспроизвелось')


def cfg_key(r):
    return (r['model'], r['data'], r['seq_len'], r['use_norm'], r.get('device', 'cpu'), r['step'] in CHECK_STEPS)


def aggregate(runs):
    """{cfg: {горизонт или 'Avg': dict(n, seeds, mse_mean, mse_std, ...)}}"""
    by = defaultdict(lambda: defaultdict(dict))  # cfg -> seed -> pred_len -> run
    for r in runs:
        by[cfg_key(r)][r['seed']][r['pred_len']] = r
    out = {}
    for cfg, seeds in by.items():
        out[cfg] = {}
        for h in HORIZONS:
            rs = [seeds[s][h] for s in sorted(seeds) if h in seeds[s]]
            if not rs:
                continue
            d = dict(n=len(rs), seeds=[r['seed'] for r in rs])
            for k in ('mse', 'mae', 'mse_bs32_drop', 'mae_bs32_drop', 'mse_dropbase'):
                d[k + '_mean'], d[k + '_std'] = mean_std([r.get(k) for r in rs])
            d['n_test'] = rs[0].get('n_test')
            d['n_test_drop'] = rs[0].get('n_test_bs32_drop')
            d['epochs'] = statistics.mean([r['epochs'] for r in rs])
            d['train_seconds'] = statistics.mean([r['train_seconds'] for r in rs])
            out[cfg][h] = d
        full = [s for s in sorted(seeds) if all(h in seeds[s] for h in HORIZONS)]
        if full:
            d = dict(n=len(full), seeds=full)
            for k in ('mse', 'mae', 'mse_bs32_drop', 'mae_bs32_drop', 'mse_dropbase'):
                per_seed = []
                for s in full:
                    vals = [seeds[s][h].get(k) for h in HORIZONS]
                    per_seed.append(statistics.mean(vals) if all(v is not None for v in vals) else None)
                d[k + '_mean'], d[k + '_std'] = mean_std(per_seed)
            out[cfg]['Avg'] = d
    return out


def main():
    runs = load_runs()
    os.makedirs(RES, exist_ok=True)
    agg = aggregate(runs)

    # ---------- all_runs.csv
    cols = ['step', 'model', 'data', 'seq_len', 'pred_len', 'use_norm', 'seed', 'device', 'torch', 'threads',
            'mse', 'mae', 'mse_bs32_drop', 'mae_bs32_drop', 'mse_bs32_nodrop', 'mae_bs32_nodrop',
            'n_train', 'n_val', 'n_test', 'n_test_bs32_drop', 'epochs', 'epoch_seconds_mean', 'train_seconds',
            'finished', 'name']
    with open(os.path.join(RES, 'all_runs.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(cols)
        for r in sorted(runs, key=lambda r: (r['step'], r['model'], r['data'], r['seq_len'], r['use_norm'], r['seed'], r['pred_len'])):
            w.writerow([r.get(c, '') if r.get(c) is not None else '' for c in cols])

    # ---------- summary.csv
    with open(os.path.join(RES, 'summary.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['model', 'data', 'seq_len', 'use_norm', 'device', 'mps_check', 'horizon', 'n_seeds', 'seeds',
                    'mse_mean', 'mse_std', 'mae_mean', 'mae_std', 'mse_bs32_drop_mean', 'mse_bs32_drop_std',
                    'mae_bs32_drop_mean', 'mae_bs32_drop_std', 'paper_mse', 'paper_mae', 'mse_dev_pct', 'verdict'])
        for cfg in sorted(agg):
            model, data, seq, norm, dev, chk = cfg
            for h in HORIZONS + ['Avg']:
                d = agg[cfg].get(h)
                if not d:
                    continue
                paper = PAPER.get((data, model, h)) if (seq == 96 and norm == 1) else None
                dv = pct(d['mse_mean'], paper[0]) if paper else None
                w.writerow([model, data, seq, norm, dev, int(chk), h, d['n'], ' '.join(map(str, d['seeds'])),
                            d['mse_mean'], d['mse_std'], d['mae_mean'], d['mae_std'],
                            d['mse_bs32_drop_mean'], d['mse_bs32_drop_std'], d['mae_bs32_drop_mean'], d['mae_bs32_drop_std'],
                            paper[0] if paper else '', paper[1] if paper else '',
                            '' if dv is None else round(dv, 3), verdict(dv) if paper else ''])

    # ---------- tables.md
    L = []
    A = L.append
    A('# Таблицы результатов')
    A('')
    A('Собрано `python3 repro/collect_results.py` %s. Готовых прогонов: %d.' % (time.strftime('%d.%m.%Y %H:%M'), len(runs)))
    A('Формат чисел: среднее ± std по сидам (выборочное std). Метрики на нормированных данных, как в статье.')
    A('')

    # прогресс
    A('## 0. Что посчитано')
    A('')
    A('| Шаг | Что | Устройство | Готово | Упало (см. logs/<шаг>/*.FAILED) |')
    A('|---|---|---|---|---|')
    done = set(r['name'] for r in runs)
    for step in jobs_mod.STEP_ORDER:
        js = jobs_mod.select([step])
        if not js:
            continue
        failed = len(glob.glob(os.path.join(ROOT, 'logs', step, '*.FAILED')))
        A('| %s | %s | %s | %d из %d | %d |' % (step, jobs_mod.STEP_TITLES.get(step, ''), jobs_mod.DEVICE[step],
                                               sum(j['name'] in done for j in js), len(js), failed))
    A('')

    def main_cfg(model, data, seq=96, norm=1):
        """Основная (не проверочная) конфигурация. Если есть и cpu, и mps - берется та, что задана шагом."""
        cands = [c for c in agg if c[:4] == (model, data, seq, norm) and not c[5]]
        assert len(cands) <= 1, 'две основные конфигурации: %s' % cands
        return agg[cands[0]] if cands else None, (cands[0][4] if cands else None)

    # T1 воспроизведение
    A('## 1. Воспроизведение Table 10 (вход 96)')
    A('')
    for data in ('ETTh1', 'ETTm1', 'Weather'):
        rows = []
        for model in ('iTransformer', 'DLinear', 'PatchTST', 'TimesNet', 'RLinear'):
            a, dev = main_cfg(model, data)
            if not a:
                continue
            for h in HORIZONS + ['Avg']:
                d = a.get(h)
                if not d:
                    continue
                p = PAPER[(data, model, h)]
                dv = pct(d['mse_mean'], p[0])
                rows.append('| %s | %s | %d | %.3f | %s | %s | %s | %.3f | %s | %s |' % (
                    model, h, d['n'], p[0], pm(d['mse_mean'], d['mse_std']), fp(dv), verdict(dv),
                    p[1], pm(d['mae_mean'], d['mae_std']), dev))
        if rows:
            A('### %s' % data)
            A('')
            A('| Модель | Горизонт | Сидов | MSE статья | MSE мы | Отклонение MSE | Вердикт | MAE статья | MAE мы | Устройство |')
            A('|---|---|---|---|---|---|---|---|---|---|')
            L.extend(rows)
            A('')

    # T2 drop_last
    A('## 2. drop_last на тесте (вход 96)')
    A('')
    A('"Все окна" - тест без потери окон (iTransformer: batch_size=1 как у авторов; TSLib: drop_last=False).')
    A('"drop_last" - тест из того же чекпоинта с batch_size=32, drop_last=True (последние `n mod 32` окон не попадают в метрику).')
    A('ΔMSE = (средняя MSE drop_last - средняя MSE на всех окнах) / средняя MSE на всех окнах, средние по сидам. Для TSLib база - тест на всех окнах с тем же батчем 32 (`mse_bs32_nodrop`), для iTransformer - обычный тест с батчем 1. В последней колонке std по сидам для сравнения с эффектом.')
    A('')
    for data in ('ETTh1', 'ETTm1', 'Weather'):
        rows = []
        order_rows = []
        for h in HORIZONS:
            rank_all, rank_drop = [], []
            for model in ('iTransformer', 'DLinear', 'PatchTST', 'TimesNet', 'RLinear'):
                a, dev = main_cfg(model, data)
                d = a.get(h) if a else None
                if not d or d['mse_bs32_drop_mean'] is None:
                    continue
                n, nd = d.get('n_test'), d.get('n_test_drop')
                lost = (n - nd) if (n and nd) else None
                dv = pct(d['mse_bs32_drop_mean'], d['mse_dropbase_mean'])
                rel_std = (100 * d['mse_std'] / d['mse_mean']) if d['mse_std'] is not None else None
                rows.append('| %s | %d | %d | %s | %s | %s | %s | %s | %s |' % (
                    model, h, d['n'], n or '-', lost if lost is not None else '-', f4(d['mse_mean']),
                    f4(d['mse_bs32_drop_mean']), '-' if dv is None else '%+.3f%%' % dv,
                    '-' if rel_std is None else '%.2f%%' % rel_std))
                rank_all.append((d['mse_mean'], model))
                rank_drop.append((d['mse_bs32_drop_mean'], model))
            if len(rank_all) > 1:
                o1 = [m for _, m in sorted(rank_all)]
                o2 = [m for _, m in sorted(rank_drop)]
                order_rows.append('| %d | %s | %s | %s |' % (h, ' < '.join(o1), ' < '.join(o2), 'нет' if o1 == o2 else 'ДА'))
        if rows:
            A('### %s' % data)
            A('')
            A('| Модель | Горизонт | Сидов | Окон в тесте | Потеряно окон | MSE все окна | MSE drop_last | ΔMSE | std по сидам / среднее |')
            A('|---|---|---|---|---|---|---|---|---|')
            L.extend(rows)
            A('')
        if order_rows:
            A('Порядок моделей по средней MSE (от лучшей к худшей):')
            A('')
            A('| Горизонт | Все окна | drop_last | Порядок поменялся |')
            A('|---|---|---|---|')
            L.extend(order_rows)
            A('')

    # T3 длина входа
    A('## 3. Длина входа (равные условия для бейзлайнов)')
    A('')
    for data in ('ETTh1', 'Weather'):
        rows = []
        for model in ('iTransformer', 'PatchTST', 'DLinear', 'RLinear'):
            for h in HORIZONS + ['Avg']:
                cells = []
                any_ = False
                for seq in (96, 336, 720):
                    a, _ = main_cfg(model, data, seq)
                    d = a.get(h) if a else None
                    cells.append(pm(d['mse_mean'], d['mse_std']) if d else '-')
                    any_ = any_ or (d is not None and seq != 96)
                if any_:
                    rows.append('| %s | %s | %s |' % (model, h, ' | '.join(cells)))
        if rows:
            A('### %s, MSE' % data)
            A('')
            A('| Модель | Горизонт | Вход 96 | Вход 336 | Вход 720 |')
            A('|---|---|---|---|---|')
            L.extend(rows)
            A('')

    # T4 нормализация
    A('## 4. Нормализация (use_norm)')
    A('')
    for data in ('ETTh1', 'Weather'):
        a1, _ = main_cfg('iTransformer', data, 96, 1)
        a0, _ = main_cfg('iTransformer', data, 96, 0)
        if not a0:
            continue
        ar, _ = main_cfg('RLinear', data)
        ad, _ = main_cfg('DLinear', data)
        A('### %s, MSE, вход 96' % data)
        A('')
        A('| Горизонт | iTransformer use_norm=1 | iTransformer use_norm=0 | Изменение | RLinear | DLinear |')
        A('|---|---|---|---|---|---|')
        for h in HORIZONS + ['Avg']:
            d1 = a1.get(h) if a1 else None
            d0 = a0.get(h)
            if not d0:
                continue
            ch = pct(d0['mse_mean'], d1['mse_mean']) if d1 else None
            dr = ar.get(h) if ar else None
            dd = ad.get(h) if ad else None
            A('| %s | %s | %s | %s | %s | %s |' % (h, pm(d1['mse_mean'], d1['mse_std']) if d1 else '-',
                                              pm(d0['mse_mean'], d0['mse_std']), fp(ch),
                                              pm(dr['mse_mean'], dr['mse_std']) if dr else '-',
                                              pm(dd['mse_mean'], dd['mse_std']) if dd else '-'))
        A('')

    # T5 проверка MPS
    chk_runs = [r for r in runs if r['step'] in CHECK_STEPS]
    if chk_runs:
        A('## 5. Проверка MPS против CPU (одни и те же сиды и гиперпараметры)')
        A('')
        A('CPU: torch 2.0.0. MPS: torch из repro/requirements-mps.txt. "Основной" - прогон, который идет в таблицы 1-4, "проверочный" - тот же прогон на другом устройстве.')
        A('')
        A('| Модель | Датасет | Горизонт | Сиды | Основной | MSE основной | Проверочный | MSE проверочный | Разница MPS к CPU |')
        A('|---|---|---|---|---|---|---|---|---|')
        main_by = {(r['model'], r['data'], r['seq_len'], r['use_norm'], r['pred_len'], r['seed']): r for r in runs if r['step'] not in CHECK_STEPS}
        groups = defaultdict(list)
        for r in chk_runs:
            m = main_by.get((r['model'], r['data'], r['seq_len'], r['use_norm'], r['pred_len'], r['seed']))
            if m:
                groups[(r['model'], r['data'], r['pred_len'], m.get('device', 'cpu'), r.get('device', 'cpu'))].append((r['seed'], m['mse'], r['mse']))
        for (model, data, h, dm, dc), pairs in sorted(groups.items()):
            pairs.sort()
            a = statistics.mean(p[1] for p in pairs)
            b = statistics.mean(p[2] for p in pairs)
            mps, cpu = (a, b) if dm == 'mps' else (b, a)
            A('| %s | %s | %d | %s | %s | %.4f | %s | %.4f | %s |' % (model, data, h, ' '.join(str(p[0]) for p in pairs), dm, a, dc, b, fp(pct(mps, cpu))))
        A('')
    old = load_runs('runs_mps_torch200')
    if old:
        A('### MPS на torch 2.0.0 (не используем)')
        A('')
        A('Первая попытка: MPS на torch 2.0.0. У iTransformer validation loss растет со второй эпохи, ранняя остановка берет первую, MSE выше, чем на CPU. Причину не выясняли. Логи: `logs/EM_torch200/`.')
        A('')
        A('| Модель | Горизонт | Сид | MSE CPU (torch 2.0.0) | MSE MPS (torch 2.0.0) |')
        A('|---|---|---|---|---|')
        cpu_by = {(r['model'], r['data'], r['seq_len'], r['pred_len'], r['seed']): r for r in runs if r['step'] not in CHECK_STEPS and r['use_norm'] == 1}
        for r in old:
            c = cpu_by.get((r['model'], r['data'], r['seq_len'], r['pred_len'], r['seed']))
            A('| %s | %d | %d | %s | %.4f |' % (r['model'], r['pred_len'], r['seed'], f4(c['mse']) if c else '-', r['mse']))
        A('')

    # T5b iTransformer: код авторов против TSLib
    e12 = agg.get(('iTransformerTSLib', 'ETTh1', 96, 1, 'cpu', False))
    own, _ = main_cfg('iTransformer', 'ETTh1')
    if e12 and own:
        A('## 5b. iTransformer из репозитория авторов против iTransformer из TSLib (ETTh1, вход 96, CPU)')
        A('')
        A('Гиперпараметры одинаковые, из скрипта авторов. Меняется только код модели и обвязки.')
        A('')
        A('| Горизонт | Сидов | Код авторов MSE | TSLib MSE | Разница | Код авторов MAE | TSLib MAE |')
        A('|---|---|---|---|---|---|---|')
        for h in HORIZONS + ['Avg']:
            a, b = own.get(h), e12.get(h)
            if not a or not b:
                continue
            A('| %s | %d | %s | %s | %s | %s | %s |' % (h, b['n'], pm(a['mse_mean'], a['mse_std']), pm(b['mse_mean'], b['mse_std']),
                                                    fp(pct(b['mse_mean'], a['mse_mean'])), pm(a['mae_mean'], a['mae_std']), pm(b['mae_mean'], b['mae_std'])))
        A('')

    # T6 время
    A('## 6. Время')
    A('')
    A('Время одного прогона (обучение + тест) при параллельной работе очереди, в секундах. Эпох - сколько эпох прошло до ранней остановки.')
    A('')
    A('| Модель | Датасет | Вход | use_norm | Устройство | Горизонт | Сидов | Эпох (среднее) | Секунд на прогон (среднее) |')
    A('|---|---|---|---|---|---|---|---|---|')
    for cfg in sorted(agg, key=lambda c: (c[1], c[0], c[2], -c[3], c[4], c[5])):
        model, data, seq, norm, dev, chk_ = cfg
        for h in HORIZONS:
            d = agg[cfg].get(h)
            if d:
                A('| %s | %s | %d | %d | %s%s | %d | %d | %.1f | %.0f |' % (model, data, seq, norm, dev, ' (проверка)' if chk_ else '', h, d['n'], d['epochs'], d['train_seconds']))
    A('')
    by_step = defaultdict(float)
    for r in runs:
        by_step[r['step']] += r['train_seconds'] + (r.get('droplast_seconds') or 0)
    A('Сумма времени прогонов по шагам (суммарное время прогонов по часам каждого прогона; прогоны шли параллельно, поэтому это не время очереди):')
    A('')
    A('| Шаг | Прогонов | Часов |')
    A('|---|---|---|')
    for step in jobs_mod.STEP_ORDER:
        n = sum(r['step'] == step for r in runs)
        if n:
            A('| %s | %d | %.2f |' % (step, n, by_step[step] / 3600))
    A('')

    open(os.path.join(RES, 'tables.md'), 'w').write('\n'.join(L))
    print('прогонов: %d -> results/all_runs.csv, results/summary.csv, results/tables.md' % len(runs))


if __name__ == '__main__':
    main()
