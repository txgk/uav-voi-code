# -*- coding: utf-8 -*-
"""Таблица 1 статьи: энтропия, текущий риск и ценность проверки для пяти заявок при двух уровнях точности проверки.
Печатает также промежуточные величины примера расчёта (заявка А) и границу нулевой ценности для класса 3."""
import numpy as np, sim

P = sim.P
CASES = [('А', 1, 0.60), ('Б', 1, 0.15), ('В', 2, 0.30), ('Г', 3, 0.06), ('Д', 3, 0.02)]      # заявка, класс, p_j
ACC = [dict(alpha=0.95, beta=0.97), dict(alpha=0.80, beta=0.80)]


def entropy(p):
    return float(-(p * np.log2(p) + (1 - p) * np.log2(1 - p)))


def row(cls, p):
    cfn = P['c_fn'][cls - 1]
    lam = P['c_fp'] / (P['c_fp'] + cfn)
    v = [max(float(sim.local_voi(p, cfn, dict(P, **a))), 0.0) for a in ACC]     # max: погрешность округления около нуля
    return lam, entropy(p), float(sim.risk(p, cfn, P['c_fp'])), v


if __name__ == '__main__':
    print('Заявка класс   p_j  lambda  H, бит    R_j   V(0,95; 0,97)  V(0,80; 0,80)')
    for name, cls, p in CASES:
        lam, h, r, v = row(cls, p)
        print(f'{name:>4s} {cls:5d} {p:6.2f} {lam:7.3f} {h:7.2f} {r:7.3f} {v[0]:12.3f} {v[1]:14.3f}')
    # пример расчёта в тексте: заявка А, alpha = 0,95, beta = 0,97
    p, cfn = 0.60, P['c_fn'][0]
    q, p1, p0 = sim.uav_update(p, 0.95, 0.97)
    r1, r0 = sim.risk(p1, cfn, 1.0), sim.risk(p0, cfn, 1.0)
    print(f'\nЗаявка А: q = {q:.3f}, p(1) = {p1:.3f}, p(0) = {p0:.3f}, R(p(1)) = {r1:.3f}, R(p(0)) = {r0:.3f}, '
          f'V = {sim.risk(p, cfn, 1.0) - q * r1 - (1 - q) * r0:.3f}')
    q, p1, p0 = sim.uav_update(p, 0.80, 0.80)
    print(f'Заявка А при точности 0,80: p(1) = {p1:.3f}, p(0) = {p0:.3f} (порог 0,25)')
    # граница нулевой ценности для класса 3: p(0) = lambda
    grid = np.linspace(0.01, 0.99, 9801)
    v = sim.local_voi(grid, P['c_fn'][2], dict(P, alpha=0.95, beta=0.97))
    print(f'Класс 3, alpha = 0,95, beta = 0,97: V_j = 0 при p_j > {grid[np.argmax(v <= 1e-12)]:.3f}')
    # границы (6) и проверка явного вида (5): V = max{0, R - E}, E = c_FP(1-beta)(1-p) + c_FN(1-alpha)p
    al, be, cfp = 0.95, 0.97, P['c_fp']
    for cls, cfn in enumerate(P['c_fn'], 1):
        lo = cfp * (1 - be) / (cfp * (1 - be) + cfn * al); hi = cfp * be / (cfp * be + cfn * (1 - al))
        g = np.linspace(0.0005, 0.9995, 1999)
        expl = np.maximum(0.0, sim.risk(g, cfn, cfp) - cfp * (1 - be) * (1 - g) - cfn * (1 - al) * g)
        assert np.allclose(expl, sim.local_voi(g, cfn, dict(P, alpha=al, beta=be)), atol=1e-12)
        print(f'Класс {cls}: границы (6) {lo:.4f} и {hi:.3f}, порог реагирования {cfp / (cfp + cfn):.3f}; явный вид (5) совпал с определением')
    # раздел 9: допустимая цена минуты ожидания для тяжёлой заявки с p = 0,3 при 15,7 мин до конца осмотра
    p, cfn, t = 0.3, P['c_fn'][2], 15.7
    v = float(sim.local_voi(np.array([p]), cfn, dict(P, alpha=al, beta=be))[0])
    print(f'Класс 3, p = 0,3: V = {v:.3f}; проверка оправданна при цене минуты ожидания < {100 * v / (t * cfn * p):.2f} % c_FN')
