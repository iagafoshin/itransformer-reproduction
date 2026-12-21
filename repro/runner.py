"""Запускает прогоны из repro/jobs.py по очереди, несколько штук параллельно.

  python repro/runner.py E1 E3 --jobs 10      # шаги E1 и E3, 10 прогонов одновременно
  python repro/runner.py --jobs 10            # все шаги на CPU в порядке приоритета
  python repro/runner.py --device mps --jobs 3   # все шаги на MPS (отдельная очередь)
  python repro/runner.py E1 --dry             # показать, что осталось посчитать

Что делает с одним прогоном:
  1. обучение + тест кодом авторов (лог: logs/<шаг>/<имя>.log);
  2. два теста из сохраненного чекпоинта (--is_training 0) для проверки drop_last:
     batch_size=32, drop_last=True и batch_size=32, drop_last=False (второй только для TSLib; лог: logs/<шаг>/<имя>.droplast.log);
  3. пишет results/runs/<имя>.json с метриками и временем;
  4. удаляет pred.npy и true.npy этого прогона (большие, пересчитываются из чекпоинта).
Готовый прогон (есть json) пропускается. Упавший прогон пишет <имя>.FAILED в logs/<шаг>/ и не останавливает остальные.
Список прогонов перечитывается перед каждым новым запуском, так что jobs.py можно дополнять на ходу.
"""
import argparse
import json
import os
import re
import subprocess
import sys
import threading
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS = os.path.join(ROOT, 'results', 'runs')
PYTHON = {
    # iTransformer: окружение с версиями из requirements.txt авторов
    'iTransformer': os.environ.get('PY_ITR', os.path.join(ROOT, '.venv', 'bin', 'python')),
    # TSLib: те же версии torch/numpy/pandas + пакеты, которые TSLib импортирует (см. repro/requirements-tslib.txt)
    'TSLib': os.environ.get('PY_TSLIB', os.path.join(ROOT, '.venv-tslib', 'bin', 'python')),
    # Прогоны на MPS (оба кода): отдельное окружение с новым torch (см. repro/requirements-mps.txt).
    # В torch 2.0.0 iTransformer на MPS дал другую MSE, чем на CPU (шаг EM, logs/EM_torch200/), поэтому версия другая.
    'mps': os.environ.get('PY_MPS', os.path.join(ROOT, '.venv-mps', 'bin', 'python')),
}
_torch_version = {}


def python_for(job):
    return PYTHON['mps'] if job.get('device') == 'mps' else PYTHON[job['code']]


def torch_version(py):
    if py not in _torch_version:
        try:
            _torch_version[py] = subprocess.check_output([py, '-c', 'import torch; print(torch.__version__)']).decode().strip()
        except Exception:
            _torch_version[py] = '?'
    return _torch_version[py]
METRIC_RE = re.compile(r'^mse:([0-9.eE+-]+|nan|inf), mae:([0-9.eE+-]+|nan|inf)', re.M)

lock = threading.Lock()
taken = set()      # имена прогонов, взятых в этом запуске (идут, готовы или упали)
last_good = []


DEVICE = 'cpu'


def load_jobs(steps):
    """Перечитывает список прогонов через отдельный процесс (чтобы подхватывать правки jobs.py)."""
    global last_good
    try:
        out = subprocess.check_output([sys.executable, os.path.join(ROOT, 'repro', 'jobs.py'), '--json', '--device', DEVICE] + steps)
        last_good = json.loads(out)
    except Exception as e:  # jobs.py сломан посреди правки - работаем по старому списку
        print('[runner] не смог перечитать jobs.py: %s' % e, flush=True)
    return last_good


def result_path(job):
    return os.path.join(RUNS, job['name'] + '.json')


LOCKS = os.path.join(ROOT, 'logs', 'locks')


def try_lock(job):
    """Файл-замок, чтобы две очереди не взяли один прогон. Замок от умершей очереди снимается."""
    os.makedirs(LOCKS, exist_ok=True)
    p = os.path.join(LOCKS, job['name'] + '.lock')
    for _ in range(2):
        try:
            fd = os.open(p, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, str(os.getpid()).encode())
            os.close(fd)
            return True
        except FileExistsError:
            try:
                os.kill(int(open(p).read().strip()), 0)
                return False  # очередь-владелец жива
            except (ValueError, ProcessLookupError, FileNotFoundError):
                try:
                    os.remove(p)
                except FileNotFoundError:
                    pass
            except PermissionError:
                return False
    return False


def unlock(job):
    try:
        os.remove(os.path.join(LOCKS, job['name'] + '.lock'))
    except FileNotFoundError:
        pass



def next_job(steps):
    only = os.environ.get('REPRO_ONLY')  # регулярное выражение по имени прогона
    with lock:
        for job in load_jobs(steps):
            if only and not re.search(only, job['name']):
                continue
            if job['name'] in taken or os.path.exists(result_path(job)):
                continue
            taken.add(job['name'])
            if not try_lock(job):
                continue  # этот прогон сейчас считает другая очередь
            return job
    return None


def setting_dirs(job, log_text):
    m = re.search(r'>>>>>>>testing : (\S+?)<<<<', log_text)
    return m.group(1) if m else None


def run_cmd(job, argv, log_path, threads, mode='w'):
    env = dict(os.environ)
    for k in ('OMP_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        env[k] = str(threads)
    env['PYTHONUNBUFFERED'] = '1'
    if job.get('device') == 'mps':
        env['PYTORCH_ENABLE_MPS_FALLBACK'] = '1'  # операции, которых нет на MPS, считаются на CPU
    cmd = [python_for(job), '-u', 'run.py'] + argv
    with open(log_path, mode) as f:
        f.write('# cwd: %s\n# cmd: %s\n# threads: %d\n# start: %s\n' % (
            job['code'], ' '.join(cmd), threads, time.strftime('%Y-%m-%d %H:%M:%S')))
        f.flush()
        t0 = time.time()
        rc = subprocess.call(cmd, cwd=os.path.join(ROOT, job['code']), stdout=f, stderr=subprocess.STDOUT, env=env)
        dt = time.time() - t0
        f.write('# end: %s, seconds: %.1f, returncode: %d\n' % (time.strftime('%Y-%m-%d %H:%M:%S'), dt, rc))
    return rc, dt


def last_metrics(log_path, k=1):
    text = open(log_path, errors='replace').read()
    found = METRIC_RE.findall(text)
    return [(float(a), float(b)) for a, b in found[-k:]], text


def test_argv(job, drop_last):
    argv = list(job['argv'])
    i = argv.index('--is_training')
    argv[i + 1] = '0'
    return argv + ['--test_batch_size', '32', '--test_drop_last', str(drop_last)]


def do_job(job, threads):
    log_dir = os.path.join(ROOT, 'logs', job['step'])
    os.makedirs(log_dir, exist_ok=True)
    log = os.path.join(log_dir, job['name'] + '.log')
    dl_log = os.path.join(log_dir, job['name'] + '.droplast.log')
    failed = os.path.join(log_dir, job['name'] + '.FAILED')
    if os.path.exists(failed):
        os.remove(failed)

    def fail(msg):
        with open(failed, 'w') as f:
            f.write(msg + '\n')
        print('[runner] УПАЛ  %s: %s' % (job['name'], msg), flush=True)

    print('[runner] старт %s %s' % (job['step'], job['name']), flush=True)
    rc, train_sec = run_cmd(job, job['argv'], log, threads)
    if rc != 0:
        return fail('обучение: код возврата %d, см. %s' % (rc, os.path.relpath(log, ROOT)))
    mets, text = last_metrics(log)
    if not mets:
        return fail('в логе нет строки mse/mae: %s' % os.path.relpath(log, ROOT))
    mse, mae = mets[-1]
    setting = setting_dirs(job, text)
    epochs = len(re.findall(r'^Epoch: \d+ cost time', text, re.M))
    epoch_times = [float(x) for x in re.findall(r'^Epoch: \d+ cost time: ([0-9.]+)', text, re.M)]
    sizes = dict(re.findall(r'^(train|val|test) (\d+)$', text, re.M))

    res = dict(job)
    res.update(mse=mse, mae=mae, setting=setting, train_seconds=round(train_sec, 1), epochs=epochs,
               epoch_seconds_mean=round(sum(epoch_times) / len(epoch_times), 2) if epoch_times else None,
               n_train=int(sizes.get('train', 0)), n_val=int(sizes.get('val', 0)), n_test=int(sizes.get('test', 0)),
               threads=threads, torch=torch_version(python_for(job)), finished=time.strftime('%Y-%m-%d %H:%M:%S'))

    # проверка drop_last: два теста из чекпоинта
    dl_sec = 0.0
    # В коде iTransformer тест с batch_size>1 без drop_last падает (np.array от батчей разного размера),
    # поэтому для него режим "все окна" - это обычный тест авторов (batch_size=1), он уже посчитан выше.
    modes = (1,) if job['code'] == 'iTransformer' else (1, 0)
    for drop in modes:
        rc, dt = run_cmd(job, test_argv(job, drop), dl_log, threads, mode='a' if drop == 0 else 'w')
        dl_sec += dt
        m2, t2 = last_metrics(dl_log)
        key = 'bs32_drop' if drop == 1 else 'bs32_nodrop'
        if rc != 0 or not m2:
            res['mse_' + key] = res['mae_' + key] = None
            res['droplast_error'] = 'тест из чекпоинта не прошел, см. %s' % os.path.relpath(dl_log, ROOT)
            continue
        res['mse_' + key], res['mae_' + key] = m2[-1]
        shapes = re.findall(r'^test shape: \((\d+),', t2, re.M)
        if shapes:
            res['n_test_' + key] = int(shapes[-1])
    res['droplast_seconds'] = round(dl_sec, 1)

    # большие массивы прогнозов не храним
    if setting:
        for fn in ('pred.npy', 'true.npy'):
            p = os.path.join(ROOT, job['code'], 'results', setting, fn)
            if os.path.exists(p):
                os.remove(p)

    os.makedirs(RUNS, exist_ok=True)
    tmp = result_path(job) + '.tmp'
    with open(tmp, 'w') as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    os.replace(tmp, result_path(job))
    print('[runner] готов %s mse=%.4f mae=%.4f (%.0f с, эпох %d)' % (job['name'], mse, mae, train_sec, epochs), flush=True)


def worker(steps, threads):
    while True:
        if os.path.exists(os.path.join(ROOT, 'repro', 'STOP')):
            print('[runner] найден файл repro/STOP, новые прогоны не беру', flush=True)
            return
        job = next_job(steps)
        if job is None:
            return
        try:
            do_job(job, threads)
        except Exception as e:  # ошибка самого запускателя не должна ронять очередь
            print('[runner] ОШИБКА запускателя на %s: %r' % (job['name'], e), flush=True)
        finally:
            unlock(job)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('steps', nargs='*', help='шаги (E1 E3 ...), по умолчанию все в порядке приоритета')
    ap.add_argument('--jobs', type=int, default=int(os.environ.get('JOBS', 10)), help='сколько прогонов одновременно')
    ap.add_argument('--threads', type=int, default=int(os.environ.get('THREADS', 1)), help='потоков torch на прогон')
    ap.add_argument('--device', default='cpu', choices=['cpu', 'mps'], help='какие прогоны брать: cpu или mps')
    ap.add_argument('--dry', action='store_true', help='только показать, что не посчитано')
    a = ap.parse_args()
    global DEVICE
    DEVICE = a.device

    jobs = load_jobs(a.steps)
    todo = [j for j in jobs if not os.path.exists(result_path(j))]
    print('[runner] прогонов в списке: %d, уже готово: %d, осталось: %d' % (len(jobs), len(jobs) - len(todo), len(todo)), flush=True)
    if a.dry:
        for j in todo:
            print(j['step'], j['name'])
        return
    for py in set(python_for(j) for j in todo):
        if not os.path.exists(py):
            sys.exit('нет python: %s (см. README, раздел про окружение)' % py)
    ts = [threading.Thread(target=worker, args=(a.steps, a.threads)) for _ in range(a.jobs)]
    for t in ts:
        t.start()
        time.sleep(0.5)
    for t in ts:
        t.join()
    print('[runner] очередь закончилась %s' % time.strftime('%Y-%m-%d %H:%M:%S'), flush=True)


if __name__ == '__main__':
    main()
