import os, sim, numpy as np, json, copy, time
from multiprocessing import Pool

R = int(os.environ.get('MC_RUNS', 200))   # число реализаций Монте-Карло
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'out')
POL = ['none', 'random', 'nearest', 'entropy', 'risk', 'voi_local', 'voi_full']


def job(args):
    pol, L, seed, over, est = args
    p = copy.deepcopy(sim.P); p.update(over)
    r = sim.run(pol, L, seed, p_=p, est=est)
    r['mae_hist'] = list(map(float, r['mae_hist']))
    return (pol, L, seed, json.dumps(over, sort_keys=True), est, {k: (float(v) if not isinstance(v, list) else v) for k, v in r.items()})


if __name__ == '__main__':
    tasks = []
    for pol in POL:                                   # E1: основной сценарий
        for s in range(R):
            tasks.append((pol, 3, s, {}, 'em'))
    for L in [1, 2, 4, 5]:                            # E2: число БПЛА
        for pol in ['random', 'nearest', 'entropy', 'risk', 'voi_local']:
            for s in range(R):
                tasks.append((pol, L, s, {}, 'em'))
    for s in range(R):                                # E3: наивная оценка
        tasks.append(('voi_local', 3, s, {}, 'naive'))
        tasks.append(('nearest', 3, s, {}, 'naive'))
        tasks.append(('entropy', 3, s, {}, 'naive'))
    for acc in [0.99, 0.95, 0.90, 0.85, 0.80, 0.75]:        # E4: точность проверки БПЛА
        over = {'alpha': acc, 'beta': acc}
        for pol in ['none', 'nearest', 'entropy', 'risk', 'voi_local']:
            for s in range(R):
                tasks.append((pol, 3, s, over, 'em'))
    t0 = time.time()
    with Pool(os.cpu_count() or 2) as pool:
        res = pool.map(job, tasks, chunksize=25)
    os.makedirs(OUT, exist_ok=True)
    json.dump(res, open(os.path.join(OUT, 'results.json'), 'w'))
    print('done', len(res), round(time.time() - t0, 1))
