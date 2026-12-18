# -*- coding: utf-8 -*-
"""Рис. 3–5: потери от числа БПЛА, ошибка оценок надёжности по циклам, потери от точности проверки.
На всех трёх рисунках отрезки – доверительные интервалы уровня 95 % по реализациям."""
import os, json, numpy as np
from collections import defaultdict
from figstyle import plt, PLOT_W, OUT, COMMA, COMMA2, save

res = json.load(open(os.path.join(OUT, 'results.json'))); D = defaultdict(list)
for pol, L, seed, over, est, r in res:
    D[(pol, L, over, est)].append((seed, r))
RB = defaultdict(list)                      # проверки устойчивости (robustness.py): оценка с поправкой Бегга–Гринса
for name, pol, est, seed, r in json.load(open(os.path.join(OUT, 'robustness.json'))):
    RB[(name, pol, est)].append(r)


def m(key, k):
    v = np.array([r[k] for s, r in D[key]]); return v.mean(), 1.96 * v.std(ddof=1) / np.sqrt(len(v))


STY = {'random': ('случайный выбор', '0.55', ':', 'v'), 'nearest': ('ближайшие заявки', '0.35', '-.', 's'),
       'entropy': ('максимум энтропии', '0.45', '--', '^'), 'risk': ('максимум текущего риска', '0.2', '--', 'D'),
       'voi_local': ('ценность информации (предлагаемая)', '0.0', '-', 'o')}
GRID = dict(alpha=0.25, lw=0.4)
nb = m(('none', 3, '{}', 'em'), 'loss')[0]

# Рис. 3: потери от числа БПЛА
fig, ax = plt.subplots(figsize=(PLOT_W, 2.45)); Ls = [1, 2, 3, 4, 5]
for pol, (lab, c, ls, mk) in STY.items():
    y = [m((pol, L, '{}', 'em'), 'loss')[0] for L in Ls]; e = [m((pol, L, '{}', 'em'), 'loss')[1] for L in Ls]
    ax.errorbar(Ls, y, yerr=e, color=c, ls=ls, marker=mk, ms=3, capsize=1.5, elinewidth=0.6, label=lab,
                mfc='white' if pol != 'voi_local' else c)
ax.axhline(nb, color='0.6', lw=0.6); ax.text(4.05, nb - 0.011, 'без проверки', fontsize=7, color='0.35')
ax.set_ylim(0.195, 0.40); ax.yaxis.set_major_formatter(COMMA)
ax.set_xlabel('Число БПЛА в группе'); ax.set_ylabel('Средние потери на заявку'); ax.set_xticks(Ls)
ax.legend(frameon=False, loc='lower left', borderaxespad=0.3, labelspacing=0.3); ax.grid(**GRID)
fig.subplots_adjust(left=0.135, right=0.985, top=0.975, bottom=0.15); save(fig, 'fig3_loss_vs_uav.png')

# Рис. 4: ошибка оценок надёжности по циклам
fig, ax = plt.subplots(figsize=(PLOT_W, 2.7)); cyc = np.arange(1, 11)
for (pol, est), (lab, c, ls, mk) in {('voi_local', 'em'): ('ЦИ + EM по всем заявкам', '0.0', '-', 'o'),
                                     ('voi_local', 'naive'): ('ЦИ + оценка по проверенным', '0.0', '--', 's'),
                                     ('voi_local', 'bg'): ('ЦИ + поправка Бегга–Гринса', '0.3', '-', 'D'),
                                     ('entropy', 'naive'): ('энтропия + оценка по проверенным', '0.45', '-.', '^'),
                                     ('nearest', 'naive'): ('ближайшие + оценка по проверенным', '0.55', ':', 'v'),
                                     ('none', 'em'): ('без проверки, EM', '0.6', '-', 'x')}.items():
    runs = RB[('base', pol, est)] if est == 'bg' else [r for s, r in D[(pol, 3, '{}', est)]]
    H = np.array([r['mae_hist'] for r in runs]); e = 1.96 * H.std(0, ddof=1) / np.sqrt(len(H))
    ax.errorbar(cyc, H.mean(0), yerr=e, color=c, ls=ls, marker=mk, ms=3, capsize=1.5, elinewidth=0.6, label=lab,
                mfc='white' if mk != 'x' else c)
ax.set_xlabel('Номер цикла мониторинга'); ax.set_ylabel('Средняя абсолютная ошибка оценок'); ax.set_xticks(cyc)
ax.legend(frameon=False, loc='upper left', borderaxespad=0.3, labelspacing=0.25, handlelength=2.6)   # над кривыми
ax.grid(**GRID); ax.set_ylim(0, 0.25); ax.set_yticks(np.arange(0, 0.26, 0.05)); ax.yaxis.set_major_formatter(COMMA)
fig.subplots_adjust(left=0.135, right=0.985, top=0.975, bottom=0.14); save(fig, 'fig4_estimation_error.png')

# Рис. 5: потери от точности проверки
fig, ax = plt.subplots(figsize=(PLOT_W, 2.45)); accs = [0.75, 0.80, 0.85, 0.90, 0.95, 0.99]


def ov(a):
    return json.dumps({'alpha': a, 'beta': a}, sort_keys=True)


for pol in ['nearest', 'entropy', 'risk', 'voi_local']:
    lab, c, ls, mk = STY[pol]; y = [m((pol, 3, ov(a), 'em'), 'loss')[0] for a in accs]
    e = [m((pol, 3, ov(a), 'em'), 'loss')[1] for a in accs]
    ax.errorbar(accs, y, yerr=e, color=c, ls=ls, marker=mk, ms=3, capsize=1.5, elinewidth=0.6, label=lab,
                mfc='white' if pol != 'voi_local' else c)
ax.axhline(nb, color='0.6', lw=0.6); ax.text(0.935, nb - 0.012, 'без проверки', fontsize=7, color='0.35')
ax.set_xlabel('Точность проверки БПЛА (чувствительность = специфичность)'); ax.set_ylabel('Средние потери на заявку')
ax.set_xticks(accs); ax.set_xlim(0.738, 1.002); ax.yaxis.set_major_formatter(COMMA); ax.xaxis.set_major_formatter(COMMA2)
ax.legend(frameon=False, loc='lower left', borderaxespad=0.3, labelspacing=0.3); ax.grid(**GRID)
fig.subplots_adjust(left=0.135, right=0.975, top=0.975, bottom=0.15); save(fig, 'fig5_accuracy.png')
