# -*- coding: utf-8 -*-
"""Время построения маршрутов (120 заявок, 3 и 5 БПЛА) и EM-оценивания по 1200 заявкам.
Результат зависит от компьютера."""
import time, numpy as np, sim

p = sim.P
rng = np.random.default_rng(0)
Z, OBS, Y, xy, sev = sim.gen_cycle(rng, p)
K = p['K']; m0, n0 = p['prior_mean'], p['prior_n']
prm = [np.full(K, m0 * n0), np.full(K, (1 - m0) * n0), np.full(K, m0 * n0), np.full(K, (1 - m0) * n0)]
pc = sim.post_p(OBS, Y, *prm, p['pi']); cfn = np.array(p['c_fn'])[sev]; base = np.array([5., 5.])
for L in (3, 5):
    t = time.perf_counter()
    for _ in range(50):
        sim.plan('voi_local', L, xy, base, OBS, Y, prm, pc, cfn, p, 1.0, rng)
    print(f'маршруты, {L} БПЛА: {(time.perf_counter() - t) / 50 * 1000:.1f} мс')
H_obs = np.vstack([sim.gen_cycle(rng, p)[1] for _ in range(10)])
H_y = np.vstack([sim.gen_cycle(rng, p)[2] for _ in range(10)])
t = time.perf_counter()
sim.em_latent_class(H_obs, H_y, np.zeros(len(H_obs)), np.zeros(len(H_obs), bool), np.full(K, .75), np.full(K, .75), p)
print(f'EM по {len(H_obs)} заявкам: {(time.perf_counter() - t) * 1000:.1f} мс')
print('ср. число сообщений на заявку (ожидание):', round(sum(p['q_cov']), 2),
      '; доля заявок без сообщений:', round(float(np.prod(1 - np.array(p['q_cov']))), 3))
