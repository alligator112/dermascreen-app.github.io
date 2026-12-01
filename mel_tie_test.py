# -*- coding: utf-8 -*-
"""
Проверка логики выбора порога на маленьких примерах с одинаковыми оценками.

Запуск:  venv\\Scripts\\python.exe mel_tie_test.py

Проверяет: максимум MEL при лимите FP, при равенстве MEL — меньше FP, затем выше порог.
"""

import numpy as np
import pandas as pd


def select_threshold(scores, is_neg, is_mel, limit):
    """Возвращает (порог, FP, MEL_найдено) по правилу: max MEL при FP<=limit;
    при равенстве MEL — меньше FP; при равенстве FP — выше порог."""
    best_key = None
    best = None
    for t in np.unique(scores):
        fp = int(((scores >= t) & is_neg).sum())
        mel = int(((scores >= t) & is_mel).sum())
        if fp > limit:
            continue
        key = (mel, -fp, t)   # max mel, min fp, max threshold
        if best_key is None or key > best_key:
            best_key = key
            best = (t, fp, mel)
    return best


def tie_info(scores, is_neg, is_mel, threshold):
    """Сколько снимков имеют оценку ровно на пороге и их тип."""
    at = int((scores == threshold).sum())
    at_neg = int(((scores == threshold) & is_neg).sum())
    at_mel = int(((scores == threshold) & is_mel).sum())
    return at, at_neg, at_mel


checks = 0


def case(name, scores, dxs, limit, expect):
    global checks
    scores = np.array(scores, dtype=np.float64)
    is_neg = np.array([d != 'mel' for d in dxs])
    is_mel = np.array([d == 'mel' for d in dxs])
    t, fp, mel = select_threshold(scores, is_neg, is_mel, limit)
    at, at_neg, at_mel = tie_info(scores, is_neg, is_mel, t)
    ok = (t, fp, mel) == expect
    checks += 1
    print('%s: порог=%.2f FP=%d MEL=%d (ожид. %s) -> %s | на границе снимков=%d (neg=%d, mel=%d)' %
          (name, t, fp, mel, expect, 'OK' if ok else 'FAIL', at, at_neg, at_mel))
    return ok


ok = True

# 1) Одинаковые оценки у отрицательных: FP=3 недостижимо (прыжок 2->4)
ok &= case(
    'недостижимый FP из-за tie (neg=0.7 дважды)',
    scores=[0.9, 0.85, 0.8, 0.7, 0.7, 0.6, 0.5],
    dxs=['neg', 'mel', 'neg', 'neg', 'neg', 'mel', 'neg'],
    limit=3,
    expect=(0.85, 1, 1),   # max MEL=1 при FP<=3; tie по MEL -> меньше FP (0.85 -> 1 FP)
)

# 2) При равенстве MEL и FP выбирается более высокий порог
ok &= case(
    'равенство MEL и FP -> выше порог',
    scores=[0.8, 0.8, 0.5],
    dxs=['mel', 'mel', 'neg'],
    limit=5,
    expect=(0.8, 0, 2),   # 0.8 и (чуть ниже) дают 2 MEL и 0 FP; выбираем выше 0.8
)

# 3) Одинаковая оценка у меланомы на границе: порог захватывает все одинаковые
ok &= case(
    'меланомы с одинаковой оценкой на границе',
    scores=[0.9, 0.7, 0.7, 0.6, 0.4],
    dxs=['neg', 'mel', 'mel', 'neg', 'neg'],
    limit=1,
    expect=(0.7, 1, 2),   # 0.7 -> 1 neg FP, 2 MEL (обе 0.7); 0.9 -> 0 FP 0 MEL
)

print()
print('Всего проверок:', checks, '| результат:', 'ALL OK' if ok else 'ЕСТЬ ОШИБКИ')
raise SystemExit(0 if ok else 1)
