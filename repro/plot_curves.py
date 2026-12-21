"""Графики обучения из логов: train, vali и test loss по эпохам.

  .venv/bin/python repro/plot_curves.py

Для каждой конфигурации (модель, датасет, вход, use_norm) рисует одну картинку results/plots/<имя>.png:
4 панели по горизонтам, линии по сидам. Берет только готовые прогоны (results/runs/*.json).
"""
import glob
import json
import os
import re
from collections import defaultdict

import matplotlib
matplotlib.use('agg')
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, 'results', 'plots')
EPOCH_RE = re.compile(r'^Epoch: (\d+), Steps: \d+ \| Train Loss: ([0-9.]+) Vali Loss: ([0-9.]+) Test Loss: ([0-9.]+)', re.M)
HORIZONS = [96, 192, 336, 720]
COLORS = {2023: 'tab:blue', 2024: 'tab:orange', 2025: 'tab:green'}


def main():
    os.makedirs(OUT, exist_ok=True)
    groups = defaultdict(list)
    for p in glob.glob(os.path.join(ROOT, 'results', 'runs', '*.json')):
        r = json.load(open(p))
        suffix = '__check_%s' % r.get('device', 'cpu') if r['step'] in ('EM', 'EM2', 'EC', 'EC2') else ''
        key = '%s__%s__sl%d__norm%d%s' % (r['model'], r['data'], r['seq_len'], r['use_norm'], suffix)
        groups[key].append(r)
    for key, runs in sorted(groups.items()):
        fig, axes = plt.subplots(1, 4, figsize=(16, 3.6))
        for ax, h in zip(axes, HORIZONS):
            for r in sorted(runs, key=lambda r: r['seed']):
                if r['pred_len'] != h:
                    continue
                log = os.path.join(ROOT, 'logs', r['step'], r['name'] + '.log')
                if not os.path.exists(log):
                    continue
                rows = EPOCH_RE.findall(open(log, errors='replace').read())
                if not rows:
                    continue
                ep = [int(x[0]) for x in rows]
                c = COLORS.get(r['seed'], 'gray')
                ax.plot(ep, [float(x[1]) for x in rows], color=c, marker='o', markersize=3, linestyle=':', label='train, сид %d' % r['seed'])
                ax.plot(ep, [float(x[2]) for x in rows], color=c, marker='o', markersize=3, linestyle='--', label='vali, сид %d' % r['seed'])
                ax.plot(ep, [float(x[3]) for x in rows], color=c, marker='o', markersize=3, linestyle='-', label='test, сид %d' % r['seed'])
            ax.set_title('горизонт %d' % h)
            ax.set_xlabel('эпоха')
            ax.grid(alpha=0.3)
        axes[0].set_ylabel('MSE loss')
        handles, labels = axes[0].get_legend_handles_labels()
        if handles:
            fig.legend(handles, labels, loc='lower center', ncol=9, fontsize=7)
        fig.suptitle(key.replace('__', ', '))
        fig.tight_layout(rect=(0, 0.08, 1, 0.95))
        fig.savefig(os.path.join(OUT, key + '.png'), dpi=110)
        plt.close(fig)
    print('картинок: %d -> results/plots/' % len(groups))


if __name__ == '__main__':
    main()
