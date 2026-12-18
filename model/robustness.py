# -*- coding: utf-8 -*-
"""Проверки устойчивости (раздел 8.5 и дополнения к разделам 8.1, 8.3, 9): дополнительные стратегии и способы
оценивания, чувствительность к доле происшествий и к цене пропуска, ошибка в принятых π, α, β, зависимые источники,
ожидание результата облёта. Результаты -> out/robustness.json, сводка печатается в консоль.

    python model/robustness.py            # расчёт (200 реализаций, ~6 мин на 2 ядрах) и сводка
    python model/robustness.py --print    # только сводка по готовому out/robustness.json"""
import os, sys, json, copy, time
import numpy as np
from multiprocessing import Pool
import sim

R = int(os.environ.get('MC_RUNS', 200))
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'out')
FILE = os.path.join(OUT, 'robustness.json')
COPY = (1, 2)   # зависимые источники: социальные сети (№ 3) повторяют мессенджеры (№ 2)

# сценарий: (обозначение, изменения параметров, [(стратегия, способ оценивания), ...])
PAIR = [('none', 'em'), ('risk', 'em'), ('voi_local', 'em')]
SCEN = [
    ('base', {}, PAIR + [('voi_abs', 'em'), ('mi', 'em'), ('entropy', 'em'), ('nearest', 'em'),
                         ('voi_local', 'naive'), ('voi_local', 'bg'), ('voi_local', 'em_ver'),
                         ('random', 'naive'), ('random', 'bg'), ('nearest', 'bg'),
                         ('voi_below', 'em'), ('voi_below3', 'em'), ('risk_below', 'em'), ('risk_below3', 'em')]),
    # прежний протокол: решения по всем заявкам цикла после облёта и переоценки надёжности источников
    ('batch', {'batch': True}, PAIR + [('entropy', 'em'), ('nearest', 'em')]),
    ('base_estpi', {'est_pi': True}, PAIR),
    # чувствительность: параметр меняется и в данных, и в методе
    ('pi15', {'pi': 0.15}, PAIR), ('pi25', {'pi': 0.25}, PAIR), ('pi45', {'pi': 0.45}, PAIR),
    ('cheap', {'c_fn': [1.5, 3.0, 6.0]}, PAIR), ('costly', {'c_fn': [6.0, 16.0, 40.0]}, PAIR),
    # ошибка спецификации: метод считает долю 0,35, фактическая другая
    ('pi25_fix', {'true': {'pi': 0.25}}, PAIR), ('pi45_fix', {'true': {'pi': 0.45}}, PAIR),
    ('pi25_est', {'true': {'pi': 0.25}, 'est_pi': True}, PAIR), ('pi45_est', {'true': {'pi': 0.45}, 'est_pi': True}, PAIR),
    # метод считает точность проверки 0,95/0,97, фактическая ниже
    ('acc90', {'true': {'alpha': 0.90, 'beta': 0.90}}, PAIR),
    ('acc85', {'true': {'alpha': 0.85, 'beta': 0.85}}, PAIR),
    ('acc80', {'true': {'alpha': 0.80, 'beta': 0.80}}, PAIR),
    # зависимые источники
    ('copy50', {'copy': COPY + (0.5,)}, PAIR + [('voi_local', 'naive'), ('voi_local', 'bg')]),
    ('copy100', {'copy': COPY + (1.0,)}, PAIR + [('voi_local', 'naive'), ('voi_local', 'bg')]),
]
KEYS = ('loss', 'ver', 'mae', 'miss_sev', 'wait', 'wait3', 'above', 'delay', 'disp', 'pi_hat',
        'mae_bg_open', 'mae_emver_open', 'd_em_bg', 'd_em_bg_pair')


def job(a):
    name, over, pol, est, seed = a
    p = copy.deepcopy(sim.P); p.update(over)
    r = sim.run(pol, 3, seed, p_=p, est=est)
    return name, pol, est, seed, {k: float(r[k]) for k in KEYS} | {
        'mae_hist': [float(x) for x in r['mae_hist']], 'k_num': [float(x) for x in r['k_num']],
        'k_den': [float(x) for x in r['k_den']]}


def compute():
    tasks = [(n, o, pol, est, s) for n, o, pe in SCEN for pol, est in pe for s in range(R)]
    t0 = time.time()
    with Pool(os.cpu_count() or 2) as pool:
        res = pool.map(job, tasks, chunksize=25)
    json.dump(res, open(FILE, 'w'))
    print('done', len(res), round(time.time() - t0, 1))


def report():
    D = {}
    for n, pol, est, s, r in json.load(open(FILE)):
        D.setdefault((n, pol, est), []).append((s, r))
    A = lambda n, pol, est, m: np.array([r[m] for s, r in sorted(D[(n, pol, est)], key=lambda x: x[0])])
    ci = lambda v: 1.96 * v.std(ddof=1) / np.sqrt(len(v))

    def gain(n, a='voi_local', b='risk', ea='em', eb='em'):
        """Парный выигрыш a над b в процентах от потерь b: среднее, полуширина 95 %-интервала, доля реализаций."""
        d = A(n, b, eb, 'loss') - A(n, a, ea, 'loss'); m = A(n, b, eb, 'loss').mean()
        return 100 * d.mean() / m, 100 * ci(d) / m, 100 * (d > 0).mean()

    print('Сценарий      без пров.  тек.риск  ценность   выигрыш над тек. риском, %   пров.(риск/цен.)')
    for n, _, _ in SCEN:
        g = gain(n)
        print(f"{n:12s} {A(n,'none','em','loss').mean():9.4f} {A(n,'risk','em','loss').mean():9.4f} "
              f"{A(n,'voi_local','em','loss').mean():9.4f}   {g[0]:5.2f} ± {g[1]:.2f} ({g[2]:.0f} % реал.)"
              f"   {A(n,'risk','em','ver').mean():.1f}/{A(n,'voi_local','em','ver').mean():.1f}"
              f"   mae(none/voi)={A(n,'none','em','mae').mean():.3f}/{A(n,'voi_local','em','mae').mean():.3f}"
              f"   pi_hat={A(n,'voi_local','em','pi_hat').mean():.3f}")
    print('\nТаблица 5 (строки в порядке статьи)')
    f = lambda x, n=3: f'{x:.{n}f}'.replace('.', ',').replace('-', '−')
    for n, title in [('base', 'Базовый сценарий'), ('pi15', 'Доля происшествий 0,15'), ('pi25', 'Доля происшествий 0,25'),
                     ('pi45', 'Доля происшествий 0,45'), ('cheap', 'Цена пропуска вдвое ниже'),
                     ('costly', 'Цена пропуска вдвое выше'), ('pi25_fix', 'Принято π = 0,35, фактически 0,25'),
                     ('pi25_est', 'То же, π оценивается'), ('pi45_fix', 'Принято π = 0,35, фактически 0,45'),
                     ('pi45_est', 'То же, π оценивается'), ('acc90', 'Фактическая точность 0,90'),
                     ('acc85', 'Фактическая точность 0,85'), ('acc80', 'Фактическая точность 0,80'),
                     ('copy50', 'Повтор половины сообщений'), ('copy100', 'Повтор всех сообщений')]:
        g = gain(n)
        print(f"| {title} | {f(A(n, 'risk', 'em', 'loss').mean())} | {f(A(n, 'voi_local', 'em', 'loss').mean())} | "
              f"{f(g[0], 1)} ± {f(g[1], 1)} | {g[2]:.0f} |")
    print('\nБазовый сценарий: дополнительные стратегии (потери ± 95 %, проверок за цикл)')
    for pol in ('voi_local', 'voi_abs', 'mi', 'entropy', 'risk'):
        v = A('base', pol, 'em', 'loss'); print(f"  {pol:10s} {v.mean():.4f} ± {ci(v):.4f}   {A('base', pol, 'em', 'ver').mean():.1f}")
    for b in ('voi_abs', 'mi'):
        print(f"  выигрыш voi_local над {b}: %.2f ± %.2f %% (%.0f %% реал.)" % gain('base', b=b))
    print('  mi против entropy: %.2f ± %.2f %% (%.0f %% реал.)' % gain('base', a='mi', b='entropy'))
    print('\nОценивание надёжности: ошибка к 10-му циклу ± 95 %, потери')
    for n in ('base', 'copy50', 'copy100'):
        for pol, est in [(p, e) for nn, _, pe in SCEN if nn == n for p, e in pe]:
            if (est != 'em' or pol in ('voi_local', 'none')):
                m = A(n, pol, est, 'mae'); l = A(n, pol, est, 'loss')
                print(f"  {n:8s} {pol:10s} {est:7s} mae={m.mean():.3f} ± {ci(m):.3f}   loss={l.mean():.4f} ± {ci(l):.4f}")
    for n in ('copy50', 'copy100'):
        print(f"  {n}: EM по всем против оценки по проверенным (naive), выигрыш %.2f ± %.2f %%" % gain(n, a='voi_local', b='voi_local', ea='em', eb='naive')[:2])
    for n in ('base', 'copy50', 'copy100'):
        print(f"  {n}: поправка Бегга–Гринса против EM по всем заявкам, выигрыш %.2f ± %.2f %%" % gain(n, a='voi_local', b='voi_local', ea='bg', eb='em')[:2])
    pi = sim.P['pi']; print('  выезд по всем заявкам без проверки: потери', (1 - pi) * sim.P['c_fp'])
    print('\nОжидание результата облёта (базовый сценарий)')
    for pol in ('risk', 'voi_local'):
        w, w3, ab, dl = (A('base', pol, 'em', k).mean() for k in ('wait', 'wait3', 'above', 'delay'))
        g = A('base', 'none', 'em', 'loss').mean() - A('base', pol, 'em', 'loss').mean()
        print(f"  {pol:10s} до конца осмотра {w:.1f} мин (класс 3: {w3:.1f}); выше порога {100*ab:.1f} % проверок; "
              f"штраф {dl:.3f} на заявку при цене минуты = c_FN; проверка окупается при цене минуты < {100*g/dl:.2f} % c_FN")
    print('  доля заявок с выездом: без проверки %.3f, ценность %.3f' % (A('base', 'none', 'em', 'disp').mean(), A('base', 'voi_local', 'em', 'disp').mean()))
    V = lambda n, pol, m: np.array([r[m] for s, r in sorted(D[(n, pol, 'em')], key=lambda x: x[0])])
    for pol in ('risk', 'voi_local'):
        kn, kd = V('base', pol, 'k_num').sum(0), V('base', pol, 'k_den').sum(0)
        print(f"  {pol:10s} допустимая цена минуты ожидания по классам 1–3, % c_FN: " + ', '.join(f'{100 * a / b:.2f}' for a, b in zip(kn, kd)))
    for kap in (0.002, 0.004, 0.01):
        lr = A('base', 'risk', 'em', 'loss') + kap * A('base', 'risk', 'em', 'delay')
        lv = A('base', 'voi_local', 'em', 'loss') + kap * A('base', 'voi_local', 'em', 'delay'); d = lr - lv
        print(f"  цена минуты {100 * kap:.1f} % c_FN: потери риск/ценность {lr.mean():.4f}/{lv.mean():.4f}, выигрыш {100 * d.mean() / lr.mean():.2f} ± {100 * ci(d) / lr.mean():.2f} %")
    print('\nРежимы без откладывания выездов (базовый сценарий)')
    nb = A('base', 'none', 'em', 'loss')
    for pol in ('voi_local', 'voi_below3', 'voi_below'):
        l = A('base', pol, 'em', 'loss'); d = nb - l
        print(f"  {pol:10s} потери {l.mean():.4f}, снижение к работе без проверки {100 * d.mean() / nb.mean():.2f} ± {100 * ci(d) / nb.mean():.2f} %, "
              f"проверок {A('base', pol, 'em', 'ver').mean():.1f}, пропуски тяжёлых {100 * A('base', pol, 'em', 'miss_sev').mean():.2f} %, выше порога {100 * A('base', pol, 'em', 'above').mean():.1f} %")
    print('  пропуски тяжёлых без проверки %.2f %%' % (100 * A('base', 'none', 'em', 'miss_sev').mean()))
    print('  выигрыш ценности над текущим риском при том же запрете: ниже порога %.2f ± %.2f %% (%.0f %% реал.)' % gain('base', a='voi_below', b='risk_below')
          + '; запрет только для класса 3: %.2f ± %.2f %% (%.0f %% реал.)' % gain('base', a='voi_below3', b='risk_below3'))
    print('\nВариант с решениями после облёта и переоценки (batch): потери ± 95 %')
    for pol in ('none', 'nearest', 'entropy', 'risk', 'voi_local'):
        l = A('batch', pol, 'em', 'loss'); print(f"  {pol:10s} {l.mean():.4f} ± {ci(l):.4f}")
    print('  выигрыш ценности над риском %.2f ± %.2f %% (%.0f %% реал.)' % gain('batch'))
    for b in ('entropy', 'nearest', 'none'):
        print(f'  выигрыш ценности над {b}: %.2f ± %.2f %%' % gain('batch', b=b)[:2])
    print('\nОценки на общей истории (отбор ведёт EM по всем заявкам), ошибка к 10-му циклу; расхождение EM и Бегга–Гринса')
    K = sim.P['K']
    for n in ('base', 'copy50', 'copy100'):
        x = {k: A(n, 'voi_local', 'em', k) for k in ('mae', 'mae_bg_open', 'mae_emver_open', 'd_em_bg', 'd_em_bg_pair')}
        rest = (K * x['d_em_bg'] - 2 * x['d_em_bg_pair']) / (K - 2)       # расхождение по остальным источникам
        print(f"  {n:8s} EM {x['mae'].mean():.3f}; Бегг–Гринс {x['mae_bg_open'].mean():.3f} ± {ci(x['mae_bg_open']):.3f}; EM по проверенным "
              f"{x['mae_emver_open'].mean():.3f} ± {ci(x['mae_emver_open']):.3f}; расхождение EM и БГ: пара мессенджеры–соцсети "
              f"{x['d_em_bg_pair'].mean():.3f} ± {ci(x['d_em_bg_pair']):.3f}, остальные источники {rest.mean():.3f}; "
              f"пара выделяется в {100 * (x['d_em_bg_pair'] > rest).mean():.0f} % реализаций")


if __name__ == '__main__':
    if '--print' not in sys.argv:
        compute()
    report()
