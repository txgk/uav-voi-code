# -*- coding: utf-8 -*-
"""Отставание жадной вставки от точного решения задачи (3) на малых примерах.

Пример: первые n заявок цикла с положительной ценностью проверки (вероятности по истинным параметрам источников).
Точное решение: динамическое программирование по подмножествам (кратчайший маршрут через подмножество, затем
лучшее разбиение на маршруты аппаратов). Сравнивается суммарная ценность выбранных заявок. Последний вариант
с укороченным вылетом повторяет избирательность основного сценария: в маршрут попадает около 20 % заявок."""
import numpy as np
import sim


def instance(seed, n, p):
    rng = np.random.default_rng(seed)
    Z, OBS, Y, xy, sev = sim.gen_cycle(rng, p)
    se, sp = np.array(p['se_true']), np.array(p['sp_true'])
    prm = [se * 100, (1 - se) * 100, sp * 100, (1 - sp) * 100]
    pcur = sim.post_p(OBS, Y, *prm, p['pi']); cfn = np.array(p['c_fn'])[sev]
    idx = np.where(sim.local_voi(pcur, cfn, p) > 1e-9)[0][:n]
    return xy[idx], OBS[idx], Y[idx], prm, pcur[idx], cfn[idx]


def exact(xy, V, L, p):
    """Наибольшая суммарная ценность при L маршрутах (L = 1 или 2)."""
    n = len(V); base = np.array([p['side_km'] / 2] * 2); N = 1 << n
    d0 = np.hypot(*(xy - base).T) / p['v_kmpm']
    D = np.hypot(xy[:, None, 0] - xy[None, :, 0], xy[:, None, 1] - xy[None, :, 1]) / p['v_kmpm']
    dp = np.full((N, n), np.inf); bit = 1 << np.arange(n)
    dp[bit, np.arange(n)] = d0
    for mask in range(1, N):
        out = np.where((mask & bit) == 0)[0]
        if len(out):
            cand = (dp[mask][:, None] + D[:, out]).min(0)
            nm = mask | bit[out]
            dp[nm, out] = np.minimum(dp[nm, out], cand)
    members = ((np.arange(N)[:, None] & bit) > 0)
    tmin = (dp + d0).min(1) + p['t_ver'] * members.sum(1); tmin[0] = 0.0
    val = np.where(tmin <= p['T_max'] + 1e-9, members @ V, -np.inf)
    if L == 1:
        return val.max()
    g = np.where(np.isfinite(val), val, 0.0)        # g[S] – лучшее допустимое подмножество внутри S
    for j in range(n):
        has = (np.arange(N) & bit[j]) > 0
        g[has] = np.maximum(g[has], g[np.arange(N)[has] ^ bit[j]])
    full = N - 1
    return np.max(np.where(np.isfinite(val), val + g[full ^ np.arange(N)], -np.inf))


def greedy(xy, OBS, Y, prm, pcur, cfn, L, p):
    base = np.array([p['side_km'] / 2] * 2)
    ch = sim.plan('voi_local', L, xy, base, OBS, Y, prm, pcur, cfn, p, 1.0, np.random.default_rng(0))
    return sim.local_voi(pcur, cfn, p)[ch].sum(), len(ch)


if __name__ == '__main__':
    for L, n, runs, tmax in ((1, 12, 200, 30.0), (2, 15, 200, 30.0), (1, 15, 200, 15.0)):
        p = dict(sim.P, T_max=tmax); ratio = []; taken = 0
        for s in range(runs):
            xy, OBS, Y, prm, pcur, cfn = instance(s, n, p)
            V = sim.local_voi(pcur, cfn, p)
            gv, gk = greedy(xy, OBS, Y, prm, pcur, cfn, L, p); ev = exact(xy, V, L, p)
            assert gv <= ev + 1e-9
            ratio.append(gv / ev); taken += gk
        r = np.array(ratio)
        print(f"БПЛА: {L}, заявок: {n}, вылет {tmax:.0f} мин, примеров: {runs}. Жадная вставка берёт {100 * taken / runs / n:.0f} % заявок "
              f"и даёт в среднем {100 * r.mean():.1f} % точного оптимума (худший пример {100 * r.min():.1f} %), "
              f"оптимум найден в {100 * (r > 1 - 1e-9).mean():.0f} % примеров")
