# -*- coding: utf-8 -*-
"""Полный прогон: эксперименты -> проверки устойчивости, мультистарт, случайные наборы источников -> сводка -> таблица 1 -> рисунки -> таблица 4
и разложение пропусков -> замеры времени -> сравнение жадной вставки с точным решением.

    python run_all.py              # всё (200 реализаций, ~30 мин на 2 ядрах)
    python run_all.py --skip-exp   # не пересчитывать эксперименты, взять готовые файлы из out/
Переменная окружения MC_RUNS задаёт число реализаций (например, MC_RUNS=10 для быстрой проверки)."""
import os, sys, subprocess

ROOT = os.path.dirname(os.path.abspath(__file__))


def run(script, *args):
    print(f'\n=== {script} {" ".join(args)} ===', flush=True)
    subprocess.run([sys.executable, os.path.join(ROOT, script), *args], check=True, cwd=ROOT)


if __name__ == '__main__':
    skip = '--skip-exp' in sys.argv
    if not skip:
        run('model/experiments.py')
    for script in ('model/robustness.py', 'model/multistart.py', 'model/random_sources.py'):
        run(script, *(['--print'] if skip else []))
    run('model/summarize.py')
    run('model/table1.py')
    run('model/fig1_scheme.py')
    run('model/fig2_routes.py')
    run('model/figs_results.py')
    run('model/structure.py')
    run('model/timing.py')
    run('model/exact_small.py')
