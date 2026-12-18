# -*- coding: utf-8 -*-
"""Рис. 1: схема метода. Шесть блоков в два ряда под полосу набора 108 мм."""
from figstyle import plt, TEXT_W, save
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

fig, ax = plt.subplots(figsize=(TEXT_W, 2.2)); ax.set_xlim(0, 100); ax.set_ylim(0, 50); ax.axis('off')
fig.subplots_adjust(left=0.005, right=0.995, top=0.99, bottom=0.01)
BW, BH, X, YT, YB = 30, 19, (0.5, 35, 69.5), 29, 2             # ширина и высота блока, левые края столбцов, ряды


def box(x, y, t, fill='white'):
    ax.add_patch(FancyBboxPatch((x, y), BW, BH, boxstyle='round,pad=0,rounding_size=1.2', fc=fill, ec='black', lw=0.7))
    ax.text(x + BW / 2, y + BH / 2, t, ha='center', va='center', fontsize=7.5, linespacing=1.15)


def arr(x1, y1, x2, y2):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle='-|>', mutation_scale=7, lw=0.7, color='black',
                                 shrinkA=0, shrinkB=0))


box(X[0], YT, 'Разнородные\nисточники сообщений\n(112, мессенджеры,\nкамеры, датчики)')
box(X[1], YT, 'Модель латентных\nклассов, EM по всем\nзаявкам: $\\theta_k$, $\\varphi_k$, $p_j$')
box(X[2], YT, 'Ценность проверки $V_j$:\nожидаемое снижение\nбайесовского риска ЛПР')
box(X[2], YB, 'Жадная вставка заявки\nс наибольшей $V_j/\\Delta t_j$\nв маршруты группы\nпри ограничении $T_{\\max}$', fill='0.92')
box(X[1], YB, 'Облёт и проверка\nвыбранных заявок\n(исходы $o_j$)')
box(X[0], YB, 'Решения ЛПР:\nреагировать /\nне реагировать')
ym, yb = YT + BH / 2, YB + BH / 2
arr(X[0] + BW, ym, X[1], ym); arr(X[1] + BW, ym, X[2], ym)                  # верхний ряд слева направо
arr(X[2] + BW / 2, YT, X[2] + BW / 2, YB + BH)                              # вниз к маршрутам
arr(X[2], yb, X[1] + BW, yb); arr(X[1], yb, X[0] + BW, yb)                  # нижний ряд справа налево
arr(X[1] + BW / 2, YB + BH, X[1] + BW / 2, YT)                              # обратная связь
ax.text(X[1] + BW / 2 + 1.2, (YB + BH + YT) / 2, '$o_j$: переоценка $\\theta_k$, $\\varphi_k$, $p_j$', fontsize=7,
        style='italic', va='center', ha='left')
save(fig, 'fig1_scheme.png')
