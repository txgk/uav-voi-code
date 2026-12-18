# -*- coding: utf-8 -*-
"""Маршруты мультистартом вместо одной жадной вставки (раздел 9): проверяем, сколько теряется на маршрутизации
и сохраняется ли преимущество ценности информации перед текущим риском при лучших маршрутах.

Построение: жадная вставка по отношению критерия ко времени вставки, затем 2-opt по каждому маршруту и довставка.
Мультистарт: одно такое построение и N_START рандомизированных, где на каждом шаге заявка выбирается из трёх
лучших с вероятностями 0,6, 0,25 и 0,15. Берётся вариант с наибольшей суммой критерия (V_j или R_j).
Модель (sim.py) не меняется: функция plan подменяется обёрткой. Результаты -> out/multistart.json.

    python model/multistart.py            # расчёт (200 реализаций, ~10 мин на 2 ядрах) и сводка
    python model/multistart.py --print    # только сводка по готовым out/multistart.json и out/results.json"""
import os, sys, json
import numpy as np
from multiprocessing import Pool
import sim

N_START = 20
TOP_P = np.array([0.6, 0.25, 0.15])
R = int(os.environ.get('MC_RUNS', 200))
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'out')
FILE = os.path.join(OUT, 'multistart.json')
ORIG_PLAN = sim.plan


def route_time(seq, xy, base, p_):
    pts = np.vstack([base[None, :], xy[seq].reshape(-1, 2), base[None, :]])
    return float(np.hypot(*(pts[1:] - pts[:-1]).T).sum() / p_['v_kmpm'] + p_['t_ver'] * len(seq))


def two_opt(seq, xy, base):
    """Разворот отрезков маршрута, пока он укорачивается."""
    order = list(seq); improved = len(order) >= 2
    while improved:
        improved = False
        P = np.vstack([base[None, :], xy[order].reshape(-1, 2), base[None, :]])
        d = lambda a, b: float(np.hypot(*(P[a] - P[b])))
        for i in range(len(order) - 1):
            for k in range(i + 1, len(order)):
                if d(i, k + 1) + d(i + 1, k + 2) < d(i, i + 1) + d(k + 1, k + 2) - 1e-9:
                    order[i:k + 1] = order[i:k + 1][::-1]; improved = True
                    break
            if improved:
                break
    return order


def build(val, L, xy, base, p_, rng=None):
    """Жадная (rng=None) или рандомизированная вставка, затем 2-opt и довставка, пока маршруты улучшаются."""
    routes = [([], 0.0) for _ in range(L)]; chosen = []; avail = val > 1e-12
    while True:
        while True:
            cand = np.where(avail)[0]
            if len(cand) == 0:
                break
            dts, ls, poss = sim.insertion_all(routes, xy, base, cand, p_)
            idx = np.where(ls >= 0)[0]
            if len(idx) == 0:
                break
            top = idx[np.argsort(-val[cand[idx]] / dts[idx])[:len(TOP_P)]]
            i = top[0] if rng is None else top[rng.choice(len(top), p=TOP_P[:len(top)] / TOP_P[:len(top)].sum())]
            j = int(cand[i]); l = int(ls[i]); seq, tt = routes[l]
            seq.insert(int(poss[i]), j); routes[l] = (seq, tt + float(dts[i])); chosen.append(j); avail[j] = False
        shorter = False
        for l, (seq, tt) in enumerate(routes):
            new = two_opt(seq, xy, base); t = route_time(new, xy, base, p_)
            if t < tt - 1e-9:
                routes[l] = (new, t); shorter = True
        if not shorter:
            break
    for seq, tt in routes:
        assert abs(route_time(seq, xy, base, p_) - tt) < 1e-6 and tt <= p_['T_max'] + 1e-6
    return float(val[chosen].sum()), chosen, routes


def plan_ms(policy, L, xy, base, OBS, Y, prm, pcur, cfn, p_, w, rng):
    if not policy.endswith('+ms'):
        return ORIG_PLAN(policy, L, xy, base, OBS, Y, prm, pcur, cfn, p_, w, rng)
    val = sim.risk(pcur, cfn, p_['c_fp']) if policy == 'risk+ms' else sim.local_voi(pcur, cfn, p_)
    best = build(val, L, xy, base, p_)
    for _ in range(N_START):
        c = build(val, L, xy, base, p_, rng)
        if c[0] > best[0] + 1e-12:
            best = c
    sim.LAST_ROUTES = best[2]
    return best[1]


sim.plan = plan_ms


def job(a):
    pol, seed = a
    r = sim.run(pol, 3, seed)
    return pol, seed, {k: float(r[k]) for k in ('loss', 'ver', 'miss_sev')}


def compute():
    with Pool(os.cpu_count() or 2) as pool:
        res = pool.map(job, [(pol, s) for pol in ('risk+ms', 'voi_local+ms') for s in range(R)], chunksize=5)
    json.dump(res, open(FILE, 'w'))


def report():
    D = {}
    for pol, seed, r in json.load(open(FILE)):
        D.setdefault(pol, {})[seed] = r['loss']
    for pol, L, seed, over, est, r in json.load(open(os.path.join(OUT, 'results.json'))):
        if pol in ('risk', 'voi_local') and L == 3 and over == '{}' and est == 'em':
            D.setdefault(pol, {})[seed] = r['loss']
    seeds = sorted(D['risk+ms']); A = lambda pol: np.array([D[pol][s] for s in seeds])

    def gain(a, b):
        d = A(b) - A(a)
        return f'{100 * d.mean() / A(b).mean():.2f} ± {100 * 1.96 * d.std(ddof=1) / np.sqrt(len(d)) / A(b).mean():.2f} %'

    print(f'Реализаций: {len(seeds)}. Потери: ' + ', '.join(f'{pol} {A(pol).mean():.4f}' for pol in ('risk', 'voi_local', 'risk+ms', 'voi_local+ms')))
    print('Мультистарт снижает потери: текущий риск на', gain('risk+ms', 'risk'), '| ценность информации на', gain('voi_local+ms', 'voi_local'))
    print('Смена критерия при жадной вставке:', gain('voi_local', 'risk'), '| при мультистарте:', gain('voi_local+ms', 'risk+ms'))


if __name__ == '__main__':
    if '--print' not in sys.argv:
        compute()
    report()
