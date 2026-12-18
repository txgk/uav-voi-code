# -*- coding: utf-8 -*-
"""Общие настройки рисунков для журнала «Информатика и автоматизация».

Страница A5 с полями 20 мм: ширина полосы набора 108 мм. Рисунки строятся сразу в конечном размере, шрифт
Times New Roman 8 pt (подписи под рисунками в журнале – 9 pt), разрешение 600 dpi (журнал требует не менее 300).
Рисунки чёрно-белые: печатная версия журнала не цветная."""
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

MM = 1 / 25.4
TEXT_W = 108 * MM            # ширина полосы набора, дюймы
PLOT_W = 96 * MM             # ширина графиков, дюймы
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'out')
plt.rcParams.update({
    'font.family': 'serif', 'font.serif': ['Times New Roman', 'Liberation Serif', 'DejaVu Serif'],
    'mathtext.fontset': 'stix', 'font.size': 8, 'axes.labelsize': 8, 'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5,
    'legend.fontsize': 7, 'axes.linewidth': 0.6, 'lines.linewidth': 1.0, 'xtick.major.width': 0.6,
    'ytick.major.width': 0.6, 'savefig.dpi': 600})
COMMA = FuncFormatter(lambda x, p: ('%g' % x).replace('.', ','))          # десятичная запятая на осях
COMMA2 = FuncFormatter(lambda x, p: ('%.2f' % x).replace('.', ','))


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(os.path.join(OUT, name)); plt.close(fig)
    print('ok', name)
