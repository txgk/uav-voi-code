# -*- coding: utf-8 -*-
"""Таблица 4 статьи и пояснения к ней: структура заявок, выбранных для проверки (классы тяжести, средняя p_j,
доля проверок с нулевой ценностью), калибровка оценок, разложение пропусков тяжёлых происшествий
на непроверенные заявки и ложноотрицательные исходы проверки.

Цикл моделирования повторяет sim.run() с дополнительными счётчиками; совпадение потерь с sim.run() проверяется."""
import os, json, numpy as np, sim
from multiprocessing import Pool

R = int(os.environ.get('MC_RUNS', 200))
NAMES = {'none': 'Без проверки', 'nearest': 'Ближайшие заявки', 'entropy': 'Максимум энтропии',
         'risk': 'Максимум текущего риска', 'voi_local': 'Ценность информации'}


def run_rec(args):
    policy, seed, over = args
    p_ = dict(sim.P); p_.update(over)
    rng = np.random.default_rng(seed); K = p_['K']
    m0, n0 = p_['prior_mean'], p_['prior_n']
    se_h, sp_h = np.full(K, m0), np.full(K, m0); nse, nsp = np.full(K, n0), np.full(K, n0)
    base = np.array([p_['side_km'] / 2] * 2); cfn_tab = np.array(p_['c_fn'])
    H_obs = np.zeros((0, K)); H_y = np.zeros((0, K)); H_ver = np.zeros(0); H_o = np.zeros(0, bool)
    rng_plan = np.random.default_rng(seed + 10_000)
    keys = ['loss', 'n', 'nver', 'zeroV', 'sumV', 'pver', 'zver', 'sev_real', 'sev_real_ver', 'miss_unver', 'miss_ver_o0', 'miss_ver_o1']
    out = dict.fromkeys(keys, 0.0); out['cls'] = np.zeros(3)
    for t in range(p_['T']):
        Z, OBS, Y, xy, sev = sim.gen_cycle(rng, p_)
        cfn = cfn_tab[sev]
        prm = [se_h * nse, (1 - se_h) * nse, sp_h * nsp, (1 - sp_h) * nsp]
        pcur = sim.post_p(OBS, Y, *prm, p_['pi'])
        chosen = [] if policy == 'none' else sim.plan(policy, 3, xy, base, OBS, Y, prm, pcur, cfn, p_, 1.0, rng_plan)
        ver = np.zeros(len(Z), bool); ver[chosen] = True
        o = np.where(Z, rng.random(len(Z)) < p_['alpha'], rng.random(len(Z)) > p_['beta'])
        H_obs = np.vstack([H_obs, OBS]); H_y = np.vstack([H_y, Y])
        H_ver = np.r_[H_ver, ver.astype(float)]; H_o = np.r_[H_o, o & ver]
        se_h, sp_h, pz_all = sim.em_latent_class(H_obs, H_y, H_ver, H_o, se_h, sp_h, p_)
        pfin = pcur.copy()            # решение по непроверенной заявке сразу, по проверяемой после её осмотра
        for j in chosen:
            po1, p1, p0 = sim.uav_update(pcur[j], p_['alpha'], p_['beta'])
            pfin[j] = p1 if o[j] else p0
        a = (cfn * pfin) > (p_['c_fp'] * (1 - pfin))
        loss = np.where(a & ~Z, p_['c_fp'], 0.0) + np.where(~a & Z, cfn, 0.0)
        V = sim.local_voi(pcur, cfn, p_)
        s3 = (sev == 2) & Z
        out['loss'] += loss.sum(); out['n'] += len(Z); out['nver'] += ver.sum()
        out['zeroV'] += (ver & (V <= 1e-12)).sum(); out['sumV'] += V[ver].sum()
        out['pver'] += pcur[ver].sum(); out['zver'] += Z[ver].sum()
        out['cls'] += np.bincount(sev[ver], minlength=3)
        out['sev_real'] += s3.sum(); out['sev_real_ver'] += (s3 & ver).sum()
        out['miss_unver'] += (s3 & ~a & ~ver).sum()
        out['miss_ver_o0'] += (s3 & ~a & ver & ~o).sum(); out['miss_ver_o1'] += (s3 & ~a & ver & o).sum()
    out['cls'] = out['cls'].tolist()
    return policy, json.dumps(over, sort_keys=True), {k: (v if k == 'cls' else float(v)) for k, v in out.items()}


if __name__ == '__main__':
    # самопроверка: потери совпадают с sim.run()
    chk = run_rec(('voi_local', 0, {}))[2]
    assert abs(chk['loss'] / chk['n'] - sim.run('voi_local', 3, 0)['loss']) < 1e-12
    A80 = {'alpha': 0.8, 'beta': 0.8}
    jobs = [(pol, s, {}) for pol in NAMES for s in range(R)] + [(pol, s, A80) for pol in ('risk', 'voi_local') for s in range(R)]
    with Pool(os.cpu_count() or 2) as P:
        res = P.map(run_rec, jobs, chunksize=20)

    def sel(pol, over='{}'):
        return [r for p, o, r in res if p == pol and o == over]

    def mean_ratio(rr, a, b):
        return float(np.mean([r[a] / max(r[b], 1) for r in rr]))

    print('Таблица 4 (базовый сценарий)')
    print(f'{"Стратегия":26s} кл.1,%  кл.2,%  кл.3,%  ср.p_j  доля реальных  V_j=0,%  сумма V_j за цикл')
    for pol in ('nearest', 'entropy', 'risk', 'voi_local'):
        rr = sel(pol)
        cls = 100 * np.mean([np.array(r['cls']) / max(r['nver'], 1) for r in rr], 0)
        print(f'{NAMES[pol]:26s} {cls[0]:6.1f} {cls[1]:7.1f} {cls[2]:7.1f} {mean_ratio(rr, "pver", "nver"):7.3f}'
              f' {mean_ratio(rr, "zver", "nver"):12.3f} {100 * mean_ratio(rr, "zeroV", "nver"):9.1f} {np.mean([r["sumV"] for r in rr]) / sim.P["T"]:12.2f}')
    print('\nПропуски тяжёлых происшествий, % от числа реальных происшествий класса 3')
    print(f'{"Стратегия":26s} {"точность":9s} всего  непровер.  после ложноотр. исхода  после полож. исхода  проверено тяжёлых реальных, %  V_j=0,%')
    for pol, over, lab in [(p, '{}', 'базовая') for p in NAMES] + [(p, json.dumps(A80, sort_keys=True), '0,80') for p in ('risk', 'voi_local')]:
        rr = sel(pol, over)
        mu, m0, m1 = (100 * mean_ratio(rr, k, 'sev_real') for k in ('miss_unver', 'miss_ver_o0', 'miss_ver_o1'))
        print(f'{NAMES[pol]:26s} {lab:9s} {mu + m0 + m1:5.2f} {mu:9.2f} {m0:16.2f} {m1:20.2f} {100 * mean_ratio(rr, "sev_real_ver", "sev_real"):22.1f}'
              f' {100 * mean_ratio(rr, "zeroV", "nver"):14.1f}')
