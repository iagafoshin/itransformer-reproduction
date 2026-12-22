# Рисунки отчета из results/summary.csv. Запуск из корня: .venv/bin/python report/make_figures.py
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

s = pd.read_csv('results/summary.csv')
H = ['96', '192', '336', '720']
COL = {'iTransformer': '#d62728', 'PatchTST': '#1f77b4', 'DLinear': '#2ca02c', 'RLinear': '#ff7f0e', 'TimesNet': '#7f7f7f'}
MRK = {'iTransformer': 'o', 'PatchTST': 's', 'DLinear': '^', 'RLinear': 'D', 'TimesNet': 'v'}
plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})

main = s[(s.seq_len == 96) & (s.use_norm == 1) & (s.mps_check == 0)]

# 1. отклонение от статьи
fig, axes = plt.subplots(1, 3, figsize=(10, 3.1), sharey=True)
for ax, d in zip(axes, ['ETTh1', 'ETTm1', 'Weather']):
    ax.axhspan(-2, 2, color='#dddddd', zorder=0)
    for y in (-5, 5):
        ax.axhline(y, color='#999999', ls='--', lw=0.8)
    ax.axhline(0, color='black', lw=0.6)
    for m in COL:
        q = main[(main.data == d) & (main.model == m)].set_index('horizon').loc[H]
        ax.plot(range(4), q.mse_dev_pct, marker=MRK[m], color=COL[m], lw=1.3, ms=5, label=m)
    ax.set_xticks(range(4)); ax.set_xticklabels(H)
    ax.set_title(d); ax.set_xlabel('горизонт'); ax.grid(alpha=0.3, axis='y')
axes[0].set_ylabel('отклонение MSE от статьи, %')
fig.legend(*axes[0].get_legend_handles_labels(), fontsize=9, frameon=False, loc='lower center', ncol=5)
fig.tight_layout(rect=(0, 0.08, 1, 1)); fig.savefig('report/fig1_deviation.png', dpi=200); plt.close(fig)

# 2. длина входа
avg = s[(s.horizon == 'Avg') & (s.use_norm == 1) & (s.mps_check == 0)]
fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.3))
for ax, d, xs in zip(axes, ['ETTh1', 'Weather'], [[96, 336, 720], [96, 336, 720]]):
    for m in ['iTransformer', 'PatchTST', 'DLinear', 'RLinear']:
        q = avg[(avg.data == d) & (avg.model == m) & (avg.seq_len.isin(xs))].sort_values('seq_len')
        if q.empty:
            continue
        x = [xs.index(v) for v in q.seq_len]
        ax.errorbar(x, q.mse_mean, yerr=q.mse_std, marker=MRK[m], color=COL[m], lw=1.3, ms=5, capsize=3, label=m)
    ax.set_xticks(range(len(xs))); ax.set_xticklabels(xs); ax.set_xlim(-0.3, len(xs) - 0.7)
    ax.set_title(d); ax.set_xlabel('длина входа'); ax.grid(alpha=0.3, axis='y')
axes[0].set_ylabel('средняя MSE по 4 горизонтам')
axes[0].legend(fontsize=8, frameon=False, loc='upper left')
fig.tight_layout(); fig.savefig('report/fig2_input_length.png', dpi=200); plt.close(fig)
