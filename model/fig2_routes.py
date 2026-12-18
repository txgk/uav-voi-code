# -*- coding: utf-8 -*-
"""Рис. 2: пример маршрутов одного цикла при выборе ближайших заявок и при выборе по ценности информации."""
import numpy as np
import sim
from figstyle import plt, TEXT_W, save

p = sim.P; rng = np.random.default_rng(7)
# «прогретая» модель: оценки надёжности после 5 циклов EM без проверок
K = p['K']; H_obs = []; H_y = []
for _ in range(5):
    Z, O, Y, xy, sev = sim.gen_cycle(rng, p); H_obs.append(O); H_y.append(Y)
H_obs = np.vstack(H_obs); H_y = np.vstack(H_y)
se, sp, _ = sim.em_latent_class(H_obs, H_y, np.zeros(len(H_obs)), np.zeros(len(H_obs), bool), np.full(K, .75), np.full(K, .75), p)
n = np.full(K, p['prior_n']); prm = [se * n, (1 - se) * n, sp * n, (1 - sp) * n]
Z, O, Y, xy, sev = sim.gen_cycle(rng, p); cfn = np.array(p['c_fn'])[sev]
pc = sim.post_p(O, Y, *prm, p['pi']); V = sim.local_voi(pc, cfn, p); base = np.array([5., 5.])
fig, axs = plt.subplots(1, 2, figsize=(TEXT_W, 2.45), sharey=True)
mk = {0: ('o', 5), 1: ('s', 6), 2: ('^', 10)}
for ax, (pol, title) in zip(axs, [('nearest', 'а) ближайшие заявки'), ('voi_local', 'б) ценность информации')]):
    ch = sim.plan(pol, 3, xy, base, O, Y, prm, pc, cfn, p, 1.0, rng); routes = sim.LAST_ROUTES
    for c in range(3):
        m = sev == c
        ax.scatter(xy[m, 0], xy[m, 1], marker=mk[c][0], s=mk[c][1], facecolors='white', edgecolors='0.55',
                   linewidths=0.4, label=f'класс {c + 1}')
    for (seq, tt), ls in zip(routes, ['-', '--', ':']):
        pts = np.vstack([base, xy[seq], base]); ax.plot(pts[:, 0], pts[:, 1], ls=ls, color='black', lw=0.7)
    for c in range(3):
        m = np.zeros(len(sev), bool); m[ch] = True; m &= (sev == c)
        ax.scatter(xy[m, 0], xy[m, 1], marker=mk[c][0], s=mk[c][1] + 4, color='black', zorder=3)
    ax.scatter([5], [5], marker='*', s=45, color='black', zorder=4)
    ax.set_xlim(0, 10); ax.set_ylim(0, 10); ax.set_aspect('equal'); ax.set_title(title, fontsize=8, pad=3)
    ax.set_xlabel('x, км', labelpad=1); ax.set_xticks(range(0, 11, 2)); ax.set_yticks(range(0, 11, 2))
    Vs = V[ch].sum()
    ax.text(0.25, 0.3, f'проверено {len(ch)}, $\\Sigma V_j$ = ' + f'{Vs:.1f}'.replace('.', ','), fontsize=7,
            bbox=dict(fc='white', ec='none', pad=0.8))
    dist = np.hypot(*(xy[ch] - base).T)
    print(pol, 'проверено', len(ch), 'сумма V', round(Vs, 2), 'по классам', np.bincount(sev[ch], minlength=3),
          'макс. удаление от базы, км', round(float(dist.max()), 2))
axs[0].set_ylabel('y, км', labelpad=1)
h, l = axs[0].get_legend_handles_labels()
fig.legend(h[:3], l[:3], loc='lower center', ncol=3, frameon=False, fontsize=7, handletextpad=0.2, columnspacing=1.5)
fig.subplots_adjust(left=0.085, right=0.99, top=0.93, bottom=0.2, wspace=0.08)
save(fig, 'fig2_routes.png')
