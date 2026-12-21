"""Список всех прогонов проекта (конфиг экспериментов).

Гиперпараметры не переписаны руками: они читаются из скриптов авторов
(iTransformer/scripts/... и TSLib/scripts/...). Здесь задается только то, что меняем мы:
сид, num_workers, длина входа, use_norm, имя прогона.

Посмотреть список: python repro/jobs.py                 (все шаги)
                   python repro/jobs.py E1 E3           (только эти шаги)
                   python repro/jobs.py --device mps    (только прогоны на MPS)
"""
import json
import os
import shlex
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

SEEDS = [2023, 2024, 2025]
HORIZONS = [96, 192, 336, 720]

# порядок шагов в очереди = приоритет
# CPU-очередь идет по шагам с DEVICE == 'cpu', MPS-очередь по шагам с DEVICE == 'mps'
STEP_ORDER = ['E1', 'E3', 'EC', 'E4', 'E4r', 'E12', 'EC2',                                        # cpu
              'EM', 'E5', 'E6', 'E7', 'E5b', 'EM2', 'E8', 'E5c', 'E9', 'E7b', 'E10', 'E11']       # mps

# Устройство по шагам. ETTh1 со входом 96 считаем на CPU, как в PREREG (кроме TimesNet).
# Все остальное - на MPS (см. DECISIONS.md).
DEVICE = {'E1': 'cpu', 'E3': 'cpu', 'EC': 'cpu', 'E4': 'cpu', 'E4r': 'cpu', 'E12': 'cpu', 'EC2': 'cpu',
          'EM': 'mps', 'E5': 'mps', 'E6': 'mps', 'E7': 'mps', 'E5b': 'mps', 'EM2': 'mps', 'E8': 'mps',
          'E5c': 'mps', 'E9': 'mps', 'E7b': 'mps', 'E10': 'mps', 'E11': 'mps'}

STEP_TITLES = {
    'E1': 'iTransformer, ETTh1, вход 96 (ядро)',
    'E3': 'iTransformer без нормализации (use_norm 0), ETTh1',
    'E4': 'DLinear и PatchTST из TSLib, ETTh1, вход 96',
    'E4r': 'RLinear (добавлен в TSLib), ETTh1, вход 96',
    'E6': 'вход 336 на ETTh1: iTransformer, DLinear, PatchTST, RLinear',
    'E8': 'ETTm1: iTransformer, DLinear, PatchTST, RLinear',
    'E5': 'iTransformer, Weather, вход 96',
    'E5b': 'DLinear, PatchTST, RLinear на Weather, вход 96',
    'E5c': 'Weather: iTransformer use_norm 0 и вход 336 (iTransformer, DLinear, PatchTST)',
    'E7': 'TimesNet, ETTh1, вход 96',
    'E7b': 'TimesNet: Weather и ETTm1',
    'EM': 'проверка MPS против CPU: iTransformer, DLinear, PatchTST на ETTh1, сид 2023',
    'EM2': 'проверка MPS против CPU, сиды 2024 и 2025',
    'EC': 'проверка MPS против CPU на Weather: iTransformer, горизонт 96, сид 2023 на CPU',
    'E9': 'вход 720 на ETTh1: iTransformer, DLinear, PatchTST',
    'E10': 'Weather, досчет 21.12: RLinear со входом 336; iTransformer и DLinear со входом 720',
    'E11': 'Weather, досчет 21.12: PatchTST со входом 720',
    'EC2': 'проверка MPS против CPU на ETTm1: iTransformer, горизонт 96, три сида на CPU',
    'E12': 'iTransformer из TSLib (models/iTransformer.py) с настройками авторов, ETTh1, вход 96',
}

DATASETS = {
    # имя: (root_path относительно папки кода, файл, --data, число переменных)
    'ETTh1': ('ETT-small', 'ETTh1.csv', 'ETTh1', 7),
    'ETTm1': ('ETT-small', 'ETTm1.csv', 'ETTm1', 7),
    'Weather': ('weather', 'weather.csv', 'custom', 21),
}

ITR_SCRIPTS = {
    'ETTh1': 'iTransformer/scripts/multivariate_forecasting/ETT/iTransformer_ETTh1.sh',
    'ETTm1': 'iTransformer/scripts/multivariate_forecasting/ETT/iTransformer_ETTm1.sh',
    'Weather': 'iTransformer/scripts/multivariate_forecasting/Weather/iTransformer.sh',
}

TSLIB_SCRIPTS = {
    ('DLinear', 'ETTh1'): 'TSLib/scripts/long_term_forecast/ETT_script/DLinear_ETTh1.sh',
    # для ETTm1 и Weather скрипта DLinear в TSLib нет: берем скрипт ETTh1 и меняем только датасет
    ('DLinear', 'ETTm1'): 'TSLib/scripts/long_term_forecast/ETT_script/DLinear_ETTh1.sh',
    ('DLinear', 'Weather'): 'TSLib/scripts/long_term_forecast/ETT_script/DLinear_ETTh1.sh',
    ('PatchTST', 'ETTh1'): 'TSLib/scripts/long_term_forecast/ETT_script/PatchTST_ETTh1.sh',
    ('PatchTST', 'ETTm1'): 'TSLib/scripts/long_term_forecast/ETT_script/PatchTST_ETTm1.sh',
    ('PatchTST', 'Weather'): 'TSLib/scripts/long_term_forecast/Weather_script/PatchTST.sh',
    ('TimesNet', 'ETTh1'): 'TSLib/scripts/long_term_forecast/ETT_script/TimesNet_ETTh1.sh',
    ('TimesNet', 'ETTm1'): 'TSLib/scripts/long_term_forecast/ETT_script/TimesNet_ETTm1.sh',
    ('TimesNet', 'Weather'): 'TSLib/scripts/long_term_forecast/Weather_script/TimesNet.sh',
    # RLinear: скрипты лежат в repro/rlinear/ (см. DECISIONS.md)
    ('RLinear', 'ETTh1'): 'repro/rlinear/RLinear_ETTh1.sh',
    ('RLinear', 'ETTm1'): 'repro/rlinear/RLinear_ETTm1.sh',
    ('RLinear', 'Weather'): 'repro/rlinear/RLinear_Weather.sh',
}


def parse_script(rel_path):
    """Читает .sh авторов. Возвращает {pred_len: {флаг: значение}} для каждого вызова run.py."""
    text = open(os.path.join(ROOT, rel_path)).read().replace('\\\n', ' ')
    model_name = None
    out = {}
    for line in text.split('\n'):
        line = line.strip()
        if line.startswith('model_name='):
            model_name = line.split('=', 1)[1]
        if not line.startswith('python'):
            continue
        toks = shlex.split(line.replace('$model_name', model_name or ''))
        toks = toks[toks.index('run.py') + 1:]
        args = {}
        i = 0
        while i < len(toks):
            key = toks[i]
            assert key.startswith('--'), (rel_path, key)
            if i + 1 < len(toks) and not toks[i + 1].startswith('--'):
                args[key] = toks[i + 1]
                i += 2
            else:
                args[key] = None  # флаг без значения
                i += 1
        out[int(args['--pred_len'])] = args
    return out


def make_job(step, model, data, seq_len, pred_len, seed, use_norm=1):
    device = DEVICE[step]
    root_dir, data_file, data_flag, n_vars = DATASETS[data]
    if model == 'iTransformer':
        code = 'iTransformer'
        args = dict(parse_script(ITR_SCRIPTS[data])[pred_len])
        args['--root_path'] = './dataset/%s/' % root_dir
        args['--seed'] = str(seed)
        if use_norm == 0:
            args['--use_norm'] = '0'
        if device == 'mps':
            args['--use_mps'] = '1'
    else:
        code = 'TSLib'
        key = (model, data)
        if model == 'iTransformerTSLib':
            # копия iTransformer внутри TSLib; скрипта для ETTh1 в TSLib нет, настройки берем из скрипта авторов
            args = dict(parse_script(ITR_SCRIPTS[data])[pred_len])
            args['--task_name'] = 'long_term_forecast'
        elif key not in TSLIB_SCRIPTS or not os.path.exists(os.path.join(ROOT, TSLIB_SCRIPTS[key])):
            return None
        else:
            args = dict(parse_script(TSLIB_SCRIPTS[key])[pred_len])
        args['--root_path'] = '../iTransformer/dataset/%s/' % root_dir
        args['--fix_seed'] = str(seed)
        if device == 'mps':
            args['--gpu_type'] = 'mps'
        else:
            args['--no_use_gpu'] = None  # считаем на CPU
        assert use_norm == 1
    assert args['--model'] == model.replace('TSLib', ''), (args['--model'], model)
    variant = 'norm%d' % use_norm
    args['--data_path'] = data_file
    args['--data'] = data_flag
    for k in ('--enc_in', '--dec_in', '--c_out'):
        args[k] = str(n_vars)
    args['--seq_len'] = str(seq_len)
    args['--model_id'] = '%s_%d_%d' % (data, seq_len, pred_len)
    # суффиксы _mps и _cpu у проверочных шагов, чтобы не затереть чекпоинт такого же основного прогона
    suffix = '_mps' if step in ('EM', 'EM2') else ('_cpu' if step in ('EC', 'EC2') else '')
    args['--des'] = '%s_seed%d%s' % (variant, seed, suffix)
    args['--num_workers'] = '0'
    args['--itr'] = '1'
    name = '%s__%s__sl%d__pl%d__%s__seed%d%s' % (model, data, seq_len, pred_len, variant, seed, suffix.replace('_', '__'))
    argv = []
    for k, v in args.items():
        argv.append(k)
        if v is not None:
            argv.append(v)
    return dict(step=step, name=name, code=code, model=model, data=data, seq_len=seq_len,
                pred_len=pred_len, seed=seed, use_norm=use_norm, device=device, argv=argv)


def grid(step, models, data, seq_len, use_norm=1, seeds=SEEDS):
    jobs = []
    for model in models:
        for seed in seeds:
            for pred_len in HORIZONS:
                j = make_job(step, model, data, seq_len, pred_len, seed, use_norm)
                if j is not None:
                    jobs.append(j)
    return jobs


def all_jobs():
    J = []
    J += grid('E1', ['iTransformer'], 'ETTh1', 96)
    J += grid('E3', ['iTransformer'], 'ETTh1', 96, use_norm=0)
    J += grid('E4', ['DLinear', 'PatchTST'], 'ETTh1', 96)
    J += grid('E4r', ['RLinear'], 'ETTh1', 96)
    J += grid('E6', ['iTransformer', 'DLinear', 'PatchTST', 'RLinear'], 'ETTh1', 336)
    J += grid('E8', ['iTransformer', 'DLinear', 'PatchTST', 'RLinear'], 'ETTm1', 96)
    J += grid('E5', ['iTransformer'], 'Weather', 96)
    J += grid('E5b', ['DLinear', 'PatchTST', 'RLinear'], 'Weather', 96)
    J += grid('E5c', ['iTransformer'], 'Weather', 96, use_norm=0)
    J += grid('E5c', ['iTransformer', 'DLinear', 'PatchTST'], 'Weather', 336)
    J += grid('E7', ['TimesNet'], 'ETTh1', 96)
    J += grid('E7b', ['TimesNet'], 'Weather', 96)
    J += grid('E7b', ['TimesNet'], 'ETTm1', 96)
    J += grid('EM', ['iTransformer', 'DLinear', 'PatchTST'], 'ETTh1', 96, seeds=[2023])
    J += grid('EM2', ['iTransformer', 'DLinear', 'PatchTST'], 'ETTh1', 96, seeds=[2024, 2025])
    J += [make_job('EC', 'iTransformer', 'Weather', 96, 96, 2023)]
    J += grid('E9', ['iTransformer', 'DLinear', 'PatchTST'], 'ETTh1', 720)
    J += grid('E12', ['iTransformerTSLib'], 'ETTh1', 96)
    J += [make_job('EC2', 'iTransformer', 'ETTm1', 96, 96, s) for s in SEEDS]
    J += grid('E10', ['RLinear'], 'Weather', 336)
    J += grid('E10', ['DLinear', 'iTransformer'], 'Weather', 720)
    J += grid('E11', ['PatchTST'], 'Weather', 720)
    names = [j['name'] for j in J]
    assert len(names) == len(set(names)), 'имена прогонов должны быть уникальны'
    return J


def select(steps=None, device='all'):
    steps = steps or STEP_ORDER
    J = all_jobs()
    out = []
    for s in steps:
        assert s in STEP_ORDER, 'нет шага %s' % s
        out += [j for j in J if j['step'] == s and device in ('all', j['device'])]
    return out


if __name__ == '__main__':
    argv = sys.argv[1:]
    as_json = '--json' in argv
    device = 'all'
    if '--device' in argv:
        i = argv.index('--device')
        device = argv[i + 1]
        del argv[i:i + 2]
    elif as_json:
        device = 'cpu'  # так вызывает jobs.py очередь CPU, запущенная до появления флага --device
    steps = [a for a in argv if not a.startswith('--')] or None
    jobs = select(steps, device)
    if as_json:
        print(json.dumps(jobs))
    else:
        for j in jobs:
            print(j['step'], j['device'], j['name'], '| cd', j['code'], '&& python run.py', ' '.join(j['argv']))
        print('всего прогонов:', len(jobs), file=sys.stderr)
