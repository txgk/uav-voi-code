"""Имитационная модель: выбор заявок ситуационного мониторинга для проверки группой БПЛА
по ценности информации; оценивание надёжности источников моделью латентных классов (EM).

Стратегии выбора (policy): none, random, nearest, entropy, risk, voi_local (предлагаемая),
voi_full (вариант с косвенной ценностью), voi_abs (ценность без деления на время вставки),
mi (взаимная информация состояния и исхода проверки), voi_below (ценность информации, но только по заявкам
ниже порога реагирования: ни один выезд не откладывается), voi_below3 (тот же запрет только для класса 3),
risk_below, risk_below3 (текущий риск с теми же запретами).
Оценивание (est): em (EM по всем заявкам), naive (только по проверенным), bg (поправка Бегга–Гринса),
em_ver (EM только по проверенным заявкам).

Проверки устойчивости. Ключ 'true' в параметрах задаёт значения, по которым порождаются данные, если они
отличаются от значений, принятых в методе (например, {'true': {'pi': 0.25}}). Ключ 'est_pi' включает оценивание
доли происшествий в EM. Ключ 'copy' = (kf, kt, rho) делает источник kt зависимым: если по заявке сообщили оба,
он с вероятностью rho повторяет сообщение источника kf.

Протокол решений. По непроверенной заявке решение принимается сразу по оценкам на начало цикла, по проверяемой –
после её осмотра (та же вероятность, уточнённая исходом проверки). Переоценка надёжности источников влияет только
на следующие циклы. Ключ 'batch' включает прежний вариант: решения по всем заявкам цикла после облёта и переоценки."""
import numpy as np
import json, sys, time

LAST_ROUTES = None   # маршруты последнего вызова plan() (для рисунка 2)

# ---------------- параметры сценария ----------------
P = dict(
    side_km=10.0,          # сторона квадратной территории, км
    M=120,                 # заявок за цикл
    T=10,                  # циклов мониторинга
    pi=0.35,               # априорная доля реальных происшествий среди кандидатов
    K=6,
    se_true=[0.85, 0.70, 0.62, 0.80, 0.92, 0.75],
    sp_true=[0.80, 0.62, 0.55, 0.90, 0.95, 0.85],
    q_cov=[0.55, 0.45, 0.60, 0.25, 0.20, 0.30],  # вероятность того, что источник даёт сообщение по событию
    prior_mean=0.75, prior_n=4.0,               # априорные Beta: среднее и «эквивалентный объём»
    sev_p=[0.5, 0.35, 0.15], c_fn=[3.0, 8.0, 20.0], c_fp=1.0,
    alpha=0.95, beta=0.97,                      # чувствительность/специфичность проверки БПЛА
    v_kmpm=0.9,                                 # 54 км/ч = 0.9 км/мин
    t_ver=2.0,                                  # время осмотра, мин
    T_max=30.0,                                 # бюджет вылета, мин
    gamma=0.8,                                  # дисконт будущих циклов
)


def gen_cycle(rng, p):
    K, M = p['K'], p['M']
    se, sp, q = map(np.array, (p['se_true'], p['sp_true'], p['q_cov']))
    Z, OBS, Y = [], [], []
    while len(Z) < M:
        # заявка регистрируется по первичному сообщению; далее по ней независимо поступают
        # подтверждающие/опровергающие сообщения из K типов источников
        z = rng.random() < p['pi']
        obs = rng.random(K) < q
        pr1 = np.where(z, se, 1 - sp)
        y = (rng.random(K) < pr1) & obs
        if p.get('copy'):                  # зависимые источники: источник kt повторяет сообщение источника kf
            kf, kt, rho = p['copy']
            if obs[kf] and obs[kt] and rng.random() < rho:
                y[kt] = y[kf]
        Z.append(z); OBS.append(obs); Y.append(y)
    Z = np.array(Z); OBS = np.array(OBS, float); Y = np.array(Y, float)
    xy = rng.random((M, 2)) * p['side_km']
    sev = rng.choice(3, size=M, p=p['sev_p'])
    return Z, OBS, Y, xy, sev


def post_p(OBS, Y, ase, bse, asp, bsp, pi):
    """Апостериорная вероятность происшествия для всех заявок; параметры могут иметь ведущие оси."""
    se = ase / (ase + bse); sp = asp / (asp + bsp)
    l1 = OBS * (Y * np.log(se)[..., None, :] + (1 - Y) * np.log(1 - se)[..., None, :])
    l0 = OBS * (Y * np.log(1 - sp)[..., None, :] + (1 - Y) * np.log(sp)[..., None, :])
    L1 = l1.sum(-1) + np.log(pi); L0 = l0.sum(-1) + np.log(1 - pi)
    return 1.0 / (1.0 + np.exp(L0 - L1))


def risk(p, cfn, cfp):
    return np.minimum(cfp * (1 - p), cfn * p)


def uav_update(p, alpha, beta):
    """Вероятность исхода o=1 и апостериоры после проверки."""
    po1 = p * alpha + (1 - p) * (1 - beta)
    p1 = p * alpha / po1
    p0 = p * (1 - alpha) / (1 - po1)
    return po1, p1, p0


def local_voi(p, cfn, p_):
    po1, p1, p0 = uav_update(p, p_['alpha'], p_['beta'])
    return risk(p, cfn, p_['c_fp']) - (po1 * risk(p1, cfn, p_['c_fp']) + (1 - po1) * risk(p0, cfn, p_['c_fp']))


def h2(x):
    x = np.clip(x, 1e-12, 1 - 1e-12)
    return -(x * np.log2(x) + (1 - x) * np.log2(1 - x))


def mutual_info(p, p_):
    """Взаимная информация состояния заявки и исхода проверки, бит."""
    q = p * p_['alpha'] + (1 - p) * (1 - p_['beta'])
    return h2(q) - p * h2(p_['alpha']) - (1 - p) * h2(p_['beta'])


def soft_counts(pz, obs, y):
    """Приращения псевдосчётчиков Beta для источников по одной заявке с апостериором pz (может быть массивом)."""
    pz = np.asarray(pz)[..., None]
    d_ase = pz * obs * y; d_bse = pz * obs * (1 - y)
    d_asp = (1 - pz) * obs * (1 - y); d_bsp = (1 - pz) * obs * y
    return d_ase, d_bse, d_asp, d_bsp


def global_voi(idx_cand, OBS, Y, prm, pcur, cfn, mask_unver, p_, w):
    """Полная ценность: локальная + косвенная (через уточнение надёжности источников), векторно по кандидатам."""
    ase, bse, asp, bsp = prm
    pc = pcur[idx_cand]
    po1, p1, p0 = uav_update(pc, p_['alpha'], p_['beta'])
    loc = risk(pc, cfn[idx_cand], p_['c_fp']) - (po1 * risk(p1, cfn[idx_cand], p_['c_fp']) + (1 - po1) * risk(p0, cfn[idx_cand], p_['c_fp']))
    obs_c, y_c = OBS[idx_cand], Y[idx_cand]          # (C,K)
    cross = np.zeros(len(idx_cand))
    base_r = risk(pcur, cfn, p_['c_fp'])             # (M,)
    for pz, prob in ((p1, po1), (p0, 1 - po1)):
        da, db, dc, dd = soft_counts(pz, obs_c, y_c)  # (C,K)
        pn = post_p(OBS, Y, ase + da, bse + db, asp + dc, bsp + dd, p_['pi'])  # (C,M)
        rn = risk(pn, cfn[None, :], p_['c_fp'])
        m = mask_unver[None, :].astype(float).copy()
        m = np.repeat(m, len(idx_cand), 0)
        m[np.arange(len(idx_cand)), idx_cand] = 0.0
        cross += prob * ((base_r[None, :] - rn) * m).sum(1)
    return loc, loc + w * cross


def insertion(routes, xy, base, j, p_):
    """Минимальное приращение времени вставки заявки j в маршруты; возвращает (dt, l, pos) или None."""
    best = None
    for l, (seq, tt) in enumerate(routes):
        pts = [base] + [xy[i] for i in seq] + [base]
        for pos in range(len(pts) - 1):
            a, b = pts[pos], pts[pos + 1]
            d = (np.hypot(*(a - xy[j])) + np.hypot(*(xy[j] - b)) - np.hypot(*(a - b))) / p_['v_kmpm'] + p_['t_ver']
            if tt + d <= p_['T_max'] + 1e-9 and (best is None or d < best[0]):
                best = (d, l, pos)
    return best


def insertion_all(routes, xy, base, cand, p_):
    """Векторная дешёвая вставка: для каждого кандидата минимальное приращение времени по всем БПЛА."""
    C = len(cand)
    best_d = np.full(C, np.inf); best_l = np.full(C, -1); best_pos = np.full(C, -1)
    X = xy[cand]
    for l, (seq, tt) in enumerate(routes):
        pts = np.vstack([base[None, :], xy[seq].reshape(-1, 2), base[None, :]])
        A, B = pts[:-1], pts[1:]
        dA = np.hypot(X[:, None, 0] - A[None, :, 0], X[:, None, 1] - A[None, :, 1])
        dB = np.hypot(X[:, None, 0] - B[None, :, 0], X[:, None, 1] - B[None, :, 1])
        dAB = np.hypot(A[:, 0] - B[:, 0], A[:, 1] - B[:, 1])
        d = (dA + dB - dAB[None, :]) / p_['v_kmpm'] + p_['t_ver']
        pos = d.argmin(1); dm = d[np.arange(C), pos]
        ok = (tt + dm <= p_['T_max'] + 1e-9) & (dm < best_d)
        best_d[ok] = dm[ok]; best_l[ok] = l; best_pos[ok] = pos[ok]
    return best_d, best_l, best_pos


def plan(policy, L, xy, base, OBS, Y, prm, pcur, cfn, p_, w, rng):
    routes = [([], 0.0) for _ in range(L)]
    chosen = []
    M = len(pcur)
    avail = np.ones(M, bool)
    prm_v = [x.copy() for x in prm]               # фиктивно обновляемые параметры (убывающая отдача)
    if policy == 'random':
        order = rng.permutation(M)
        for j in order:
            d, l, pos = insertion_all(routes, xy, base, np.array([j]), p_)
            if l[0] >= 0:
                seq, tt = routes[l[0]]; seq.insert(int(pos[0]), j); routes[l[0]] = (seq, tt + d[0]); chosen.append(j)
        global LAST_ROUTES; LAST_ROUTES = routes
        return chosen
    while True:
        cand = np.where(avail)[0]
        if len(cand) == 0:
            break
        dts_all, ls, poss = insertion_all(routes, xy, base, cand, p_)
        fm = ls >= 0
        feas = cand[fm]
        if len(feas) == 0:
            break
        dts = dts_all[fm]
        ins_all = {int(j): (dts_all[i], int(ls[i]), int(poss[i])) for i, j in enumerate(cand) if fm[i]}
        if policy == 'nearest':
            score = -dts
        elif policy == 'entropy':
            pc = np.clip(pcur[feas], 1e-9, 1 - 1e-9)
            H = -(pc * np.log2(pc) + (1 - pc) * np.log2(1 - pc))
            score = H / dts
        elif policy == 'risk':
            score = risk(pcur[feas], cfn[feas], p_['c_fp']) / dts
        elif policy == 'voi_local':
            score = local_voi(pcur[feas], cfn[feas], p_) / dts
        elif policy == 'voi_abs':
            score = local_voi(pcur[feas], cfn[feas], p_)
        elif policy == 'mi':
            score = mutual_info(pcur[feas], p_) / dts
        elif policy in ('risk_below', 'risk_below3'):
            above = pcur[feas] > p_['c_fp'] / (p_['c_fp'] + cfn[feas])
            if policy == 'risk_below3':
                above &= cfn[feas] >= max(p_['c_fn'])
            score = np.where(above, 0.0, risk(pcur[feas], cfn[feas], p_['c_fp'])) / dts
        elif policy in ('voi_below', 'voi_below3'):
            above = pcur[feas] > p_['c_fp'] / (p_['c_fp'] + cfn[feas])
            if policy == 'voi_below3':
                above &= cfn[feas] >= max(p_['c_fn'])
            score = np.where(above, 0.0, local_voi(pcur[feas], cfn[feas], p_)) / dts
        elif policy == 'voi_full':
            unver = avail.copy()
            _, full = global_voi(feas, OBS, Y, prm_v, pcur, cfn, unver, p_, w)
            score = full / dts
        else:
            raise ValueError(policy)
        k = int(np.argmax(score))
        if policy != 'nearest' and score[k] <= 1e-12:
            break
        j = int(feas[k])
        d, l, pos = ins_all[j]
        seq, tt = routes[l]; seq.insert(pos, j); routes[l] = (seq, tt + d)
        chosen.append(j); avail[j] = False
        if policy == 'voi_full':          # фиктивное наблюдение: ожидаемые псевдосчётчики
            da, db, dc, dd = soft_counts(pcur[j], OBS[j], Y[j])
            prm_v = [prm_v[0] + da, prm_v[1] + db, prm_v[2] + dc, prm_v[3] + dd]
    globals()['LAST_ROUTES'] = routes
    return chosen


def em_core(H_obs, H_y, H_ver, H_o, se, sp, p_, iters=40, pi=None, est_pi=False):
    """MAP-EM модели латентных классов; при est_pi=True на шаге M оценивается и доля происшествий."""
    m0, n0 = p_['prior_mean'], p_['prior_n']
    a0, b0 = m0 * n0, (1 - m0) * n0
    pi = p_['pi'] if pi is None else pi
    al, be = p_['alpha'], p_['beta']
    uav_llr = np.where(H_o, np.log(al / (1 - be)), np.log((1 - al) / be)) * H_ver
    for _ in range(iters):
        llr = (H_obs * (H_y * (np.log(se) - np.log(1 - sp)) + (1 - H_y) * (np.log(1 - se) - np.log(sp)))).sum(1)
        pz = 1.0 / (1.0 + np.exp(-(np.log(pi / (1 - pi)) + llr + uav_llr)))
        se = (a0 + (pz[:, None] * H_obs * H_y).sum(0)) / (a0 + b0 + (pz[:, None] * H_obs).sum(0))
        sp = (a0 + ((1 - pz)[:, None] * H_obs * (1 - H_y)).sum(0)) / (a0 + b0 + ((1 - pz)[:, None] * H_obs).sum(0))
        if est_pi:
            pi = (1.0 + pz.sum()) / (2.0 + len(pz))
    return se, sp, pz, pi


def em_latent_class(H_obs, H_y, H_ver, H_o, se, sp, p_, iters=40):
    """MAP-EM модели латентных классов по всем накопленным заявкам (проверенным и непроверенным)."""
    return em_core(H_obs, H_y, H_ver, H_o, se, sp, p_, iters)[:3]


def begg_greenes(H_obs, H_y, H_ver, H_o, p_):
    """Оценки надёжности источников с поправкой Бегга–Гринса на частичную верификацию. Долю происшествий при
    каждом ответе источника берём по проверенным заявкам (с поправкой на ошибки самой проверки), частоты
    ответов источника – по всем заявкам."""
    m0, n0 = p_['prior_mean'], p_['prior_n']
    a0, b0 = m0 * n0, (1 - m0) * n0
    al, be = p_['alpha'], p_['beta']
    K = H_obs.shape[1]
    se = np.empty(K); sp = np.empty(K)
    v = H_ver > 0
    for k in range(K):
        n = np.zeros(2); r = np.zeros(2)
        for t in (0, 1):
            m = (H_obs[:, k] > 0) & (H_y[:, k] == t)
            n[t] = m.sum()
            f = (H_o[m & v].sum() + 0.5) / ((m & v).sum() + 1.0)          # доля положительных исходов проверки
            r[t] = np.clip((f - (1 - be)) / (al + be - 1), 0.0, 1.0)      # доля происшествий при ответе t
        se[k] = (a0 + r[1] * n[1]) / (a0 + b0 + r[1] * n[1] + r[0] * n[0])
        sp[k] = (a0 + (1 - r[0]) * n[0]) / (a0 + b0 + (1 - r[0]) * n[0] + (1 - r[1]) * n[1])
    return se, sp


def arrival_times(routes, xy, base, p_):
    """Время от начала вылета до конца осмотра каждой заявки маршрута, мин: {заявка: время}."""
    out = {}
    for seq, _ in routes:
        t = 0.0; cur = base
        for j in seq:
            t += np.hypot(*(cur - xy[j])) / p_['v_kmpm'] + p_['t_ver']
            out[int(j)] = t; cur = xy[j]
    return out


def run(policy, L, seed, p_=P, record=False, est='em'):
    rng = np.random.default_rng(seed)
    pt = dict(p_); pt.update(p_.get('true', {}))   # параметры порождения данных; по умолчанию те же, что в методе
    pi_h = p_['pi']                                # доля происшествий, принятая в методе (или её текущая оценка)
    K = p_['K']
    m0, n0 = p_['prior_mean'], p_['prior_n']
    se_h, sp_h = np.full(K, m0), np.full(K, m0)
    nse, nsp = np.full(K, n0), np.full(K, n0)      # «эффективный объём» достоверной информации об источниках
    base = np.array([p_['side_km'] / 2] * 2)
    cfn_tab = np.array(p_['c_fn'])
    se_t, sp_t = np.array(pt['se_true']), np.array(pt['sp_true'])
    lam = p_['c_fp'] / (p_['c_fp'] + cfn_tab)       # пороги реагирования по классам тяжести
    w_sum = 0.0; w3_sum = 0.0; n3_ver = 0; n_above = 0; delay = 0.0; n_disp = 0
    k_num = np.zeros(3); k_den = np.zeros(3)        # для допустимой цены минуты ожидания по классам тяжести
    tot_loss = 0.0; n_claims = 0; n_ver = 0; miss_sev = 0; n_sev = 0; fp = 0; fn = 0
    mae_hist = []; sev_ver = np.zeros(3); p_ver = []; z_ver = []
    H_obs = np.zeros((0, K)); H_y = np.zeros((0, K)); H_ver = np.zeros(0); H_o = np.zeros(0, bool)
    rng_plan = np.random.default_rng(seed + 10_000)
    for t in range(p_['T']):
        Z, OBS, Y, xy, sev = gen_cycle(rng, pt)
        cfn = cfn_tab[sev]
        prm = [se_h * nse, (1 - se_h) * nse, sp_h * nsp, (1 - sp_h) * nsp]
        pcur = post_p(OBS, Y, *prm, pi_h)
        w = sum(p_['gamma'] ** s for s in range(p_['T'] - t))
        chosen = [] if (policy == 'none' or L == 0) else plan(policy, L, xy, base, OBS, Y, prm, pcur, cfn, p_, w, rng_plan)
        for j in chosen:
            sev_ver[sev[j]] += 1; p_ver.append(pcur[j]); z_ver.append(Z[j])
        # проверка БПЛА
        ver = np.zeros(len(Z), bool); ver[chosen] = True
        o = np.where(Z, rng.random(len(Z)) < pt['alpha'], rng.random(len(Z)) > pt['beta'])
        t_arr = arrival_times(LAST_ROUTES, xy, base, p_) if chosen else {}
        if est == 'em':
            # накопление истории и переоценка надёжности источников по модели латентных классов
            H_obs = np.vstack([H_obs, OBS]); H_y = np.vstack([H_y, Y])
            H_ver = np.r_[H_ver, ver.astype(float)]; H_o = np.r_[H_o, o & ver]
            se_h, sp_h, pz_all, pi_h = em_core(H_obs, H_y, H_ver, H_o, se_h, sp_h, p_, pi=pi_h,
                                               est_pi=p_.get('est_pi', False))
            vmask = H_ver > 0
            nse = n0 + (pz_all[vmask, None] * H_obs[vmask]).sum(0)
            nsp = n0 + ((1 - pz_all[vmask])[:, None] * H_obs[vmask]).sum(0)
            pfin = pz_all[-len(Z):]
        elif est in ('bg', 'em_ver'):
            # оценки по проверенным заявкам с поправкой на отбор (bg) или тем же EM, но только по проверенным (em_ver)
            H_obs = np.vstack([H_obs, OBS]); H_y = np.vstack([H_y, Y])
            H_ver = np.r_[H_ver, ver.astype(float)]; H_o = np.r_[H_o, o & ver]
            vm = H_ver > 0
            if est == 'bg':
                se_h, sp_h = begg_greenes(H_obs, H_y, H_ver, H_o, p_)
            else:
                se_h, sp_h, _ = em_latent_class(H_obs[vm], H_y[vm], H_ver[vm], H_o[vm], se_h, sp_h, p_)
            nse = np.full(K, n0); nsp = np.full(K, n0)
            prm = [se_h * nse, (1 - se_h) * nse, sp_h * nsp, (1 - sp_h) * nsp]
            pfin = post_p(OBS, Y, *prm, pi_h)
            for j in chosen:
                po1, p1, p0 = uav_update(pfin[j], p_['alpha'], p_['beta'])
                pfin[j] = p1 if o[j] else p0
        else:
            # «наивная» оценка: псевдосчётчики только по проверенным заявкам
            for j in chosen:
                po1, p1, p0 = uav_update(pcur[j], p_['alpha'], p_['beta'])
                da, db, dc, dd = soft_counts(p1 if o[j] else p0, OBS[j], Y[j])
                prm = [prm[0] + da, prm[1] + db, prm[2] + dc, prm[3] + dd]
            se_h = prm[0] / (prm[0] + prm[1]); sp_h = prm[2] / (prm[2] + prm[3])
            nse = prm[0] + prm[1]; nsp = prm[2] + prm[3]
            pfin = post_p(OBS, Y, *prm, pi_h)
            for j in chosen:
                po1, p1, p0 = uav_update(pfin[j], p_['alpha'], p_['beta'])
                pfin[j] = p1 if o[j] else p0
        if not p_.get('batch'):
            pfin = pcur.copy()
            for j in chosen:
                po1, p1, p0 = uav_update(pcur[j], p_['alpha'], p_['beta'])
                pfin[j] = p1 if o[j] else p0
        # решения ЛПР по заявкам текущего цикла
        a = (cfn * pfin) > (p_['c_fp'] * (1 - pfin))
        loss = np.where(a & ~Z, p_['c_fp'], 0.0) + np.where(~a & Z, cfn, 0.0)
        tot_loss += loss.sum(); n_claims += len(Z); n_ver += ver.sum()
        fp += (a & ~Z).sum(); fn += (~a & Z).sum()
        s3 = (sev == 2) & Z; n_sev += s3.sum(); miss_sev += (s3 & ~a).sum()
        mae_hist.append(float(np.mean(np.abs(np.r_[se_h - se_t, sp_h - sp_t]))))
        # ожидание результата облёта: время до конца осмотра; «выше порога» – заявки, по которым без проверки
        # выезжали бы сразу; delay – сумма c_FN * минуты ожидания по таким заявкам с реальным происшествием
        n_disp += a.sum()
        for j in chosen:
            w_sum += t_arr[j]
            if sev[j] == 2:
                w3_sum += t_arr[j]; n3_ver += 1
            if pcur[j] > lam[sev[j]]:
                n_above += 1
                k_num[sev[j]] += float(local_voi(pcur[j], cfn[j], p_)); k_den[sev[j]] += t_arr[j] * cfn[j] * pcur[j]
                if Z[j]:
                    delay += cfn[j] * t_arr[j]
    # оценки по проверенным заявкам на той же истории, что у основной оценки (отбор один и тот же)
    sh = dict(mae_bg_open=0.0, mae_emver_open=0.0, d_em_bg=0.0, d_em_bg_pair=0.0)
    if est == 'em' and n_ver > 0:
        vm = H_ver > 0
        bs, bp = begg_greenes(H_obs, H_y, H_ver, H_o, p_)
        es, ep, _ = em_latent_class(H_obs[vm], H_y[vm], H_ver[vm], H_o[vm], np.full(K, m0), np.full(K, m0), p_)
        dif = np.abs(np.r_[se_h - bs, sp_h - bp]); kk = list(p_['copy'][:2]) if p_.get('copy') else [1, 2]
        sh = dict(mae_bg_open=float(np.mean(np.abs(np.r_[bs - se_t, bp - sp_t]))),
                  mae_emver_open=float(np.mean(np.abs(np.r_[es - se_t, ep - sp_t]))),
                  d_em_bg=float(dif.mean()), d_em_bg_pair=float(np.mean(np.r_[dif[kk], dif[[K + k for k in kk]]])))
    return dict(k_num=list(k_num), k_den=list(k_den), **sh, loss=tot_loss / n_claims, ver=n_ver / p_['T'], fp=fp / n_claims, fn=fn / n_claims,
                miss_sev=miss_sev / max(n_sev, 1), mae=mae_hist[-1], mae_hist=mae_hist,
                sev_ver=list(sev_ver / max(sev_ver.sum(), 1)), p_ver=float(np.mean(p_ver)) if p_ver else 0.0, z_ver=float(np.mean(z_ver)) if z_ver else 0.0,
                wait=w_sum / max(n_ver, 1), wait3=w3_sum / max(n3_ver, 1), above=n_above / max(n_ver, 1),
                delay=delay / n_claims, disp=n_disp / n_claims, pi_hat=float(pi_h))


if __name__ == '__main__':
    t0 = time.time()
    r = run('voi_full', 3, 1)
    print(r, time.time() - t0)
