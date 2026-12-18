# -*- coding: utf-8 -*-
"""Случайные наборы параметров источников (раздел 8.5): выигрыш ценности информации над текущим риском
не на одном наборе таблицы 2, а на NC случайных. В наборе c чувствительности θ_k равномерны на [0,60; 0,95],
специфичности φ_k на [0,55; 0,95], вероятности сообщения по заявке на [0,20; 0,60], источников шесть.
Результаты -> out/random_sources.json.

    python model/random_sources.py            # расчёт (16 наборов по 50 реализаций, ~1,5 мин) и сводка
    python model/random_sources.py --print    # только сводка по готовому out/random_sources.json"""
import os, sys, json, copy
import numpy as np
from multiprocessing import Pool
import sim

NC = int(os.environ.get('NC', 16))
R = int(os.environ.get('MC_RUNS_SETS', 50))
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'out')
FILE = os.path.join(OUT, 'random_sources.json')


def conf(c):
    g = np.random.default_rng(777 + c)
    return dict(se_true=list(g.uniform(0.60, 0.95, 6)), sp_true=list(g.uniform(0.55, 0.95, 6)), q_cov=list(g.uniform(0.20, 0.60, 6)))


def job(a):
    c, pol, seed = a
    p = copy.deepcopy(sim.P); p.update(conf(c))
    return c, pol, seed, float(sim.run(pol, 3, seed, p_=p)['loss'])


def compute():
    with Pool(os.cpu_count() or 2) as pool:
        res = pool.map(job, [(c, pol, s) for c in range(NC) for pol in ('risk', 'voi_local') for s in range(R)], chunksize=25)
    json.dump(res, open(FILE, 'w'))


def report():
    D = {}
    for c, pol, seed, loss in json.load(open(FILE)):
        D.setdefault(pol, {})[(c, seed)] = loss
    keys = sorted(D['risk']); a = np.array([D['voi_local'][k] for k in keys]); b = np.array([D['risk'][k] for k in keys]); d = b - a
    sets = sorted({k[0] for k in keys})
    g = np.array([100 * d[[k[0] == c for k in keys]].mean() / b[[k[0] == c for k in keys]].mean() for c in sets])
    print(f'Наборов: {len(sets)}, пар реализаций: {len(d)}. Выигрыш ценности информации над текущим риском по всем парам: '
          f'{100 * d.mean() / b.mean():.2f} ± {100 * 1.96 * d.std(ddof=1) / np.sqrt(len(d)) / b.mean():.2f} %')
    print(f'По наборам: медиана {np.median(g):.2f} %, от {g.min():.2f} до {g.max():.2f} %, положителен в {(g > 0).sum()} из {len(g)}')


if __name__ == '__main__':
    if '--print' not in sys.argv:
        compute()
    report()
