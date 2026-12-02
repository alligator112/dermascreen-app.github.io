# -*- coding: utf-8 -*-
"""
Проверка совместного подбора двух порогов select_two_thresholds.

Проверяет: точный лимит FP, известный оптимум, повторяющиеся баллы, двойное
срабатывание на одном снимке (FP один раз), точную границу лимита (включительно),
допустимый вариант без срабатываний, детерминированный tie-break и совпадение
с независимым перебором на маленьких случайных выборках.

Запуск:  python -m tests.test_thresholds
"""

import unittest

import numpy as np
from experiments.phone import phone_branches as pb

ok = True


def check(name, cond, detail=''):
    global ok
    print(('PASS  ' if cond else 'FAIL  ') + name + (' :: ' + str(detail) if detail else ''))
    ok = ok and bool(cond)


def run(mel, can, dx, benign, frac=27 / 477.0, count=None):
    return pb.select_two_thresholds(np.array(mel, float), np.array(can, float),
                                    np.array(dx), np.array(benign, bool),
                                    fp_limit_frac=frac, fp_limit_count=count)


def reference(mel, can, dx, benign, limit):
    """Независимый перебор: уникальные значения + sentinel -1.0 (всегда) и 2.0 (никогда)."""
    mel, can = np.array(mel, float), np.array(can, float)
    dx, benign = np.array(dx), np.array(benign, bool)
    is_mel, is_bcc, is_scc = dx == 'MEL', dx == 'BCC', dx == 'SCC'
    mt, bt, st = is_mel.sum(), is_bcc.sum(), is_scc.sum()

    def cands(s):
        return list(np.unique(s)) + [-1.0, 2.0]

    best = None
    for t1 in cands(mel):
        for t2 in cands(can):
            sig = (mel >= t1) | (can >= t2)
            fp = int((sig & benign).sum())
            if fp > limit:
                continue
            mf, bf, sf = int((sig & is_mel).sum()), int((sig & is_bcc).sum()), int((sig & is_scc).sum())
            mean_bc = ((bf / bt if bt else 0.0) + (sf / st if st else 0.0)) / 2.0
            key = (mf, mean_bc, -fp, -t1, -t2)
            if best is None or key > best[0]:
                best = (key, mf, bf, sf, fp)
    return best[1:]


def run_checks():
    global ok
    ok = True
    # 1. точный лимит FP: 27/477 от 477 = 27; 10% от 477 = 47
    #    (лимит считается от числа доброкачественных в переданной выборке)
    mel477 = [0.9] + [0.01] * 477
    can477 = [0.1] * 478
    dx477 = ['MEL'] + ['NEV'] * 477
    ben477 = [False] + [True] * 477
    r = run(mel477, can477, dx477, ben477, frac=27 / 477.0)
    check('лимит FP: 27/477 × 477 = 27', r['fp_limit'] == 27 and r['benign_total'] == 477,
          r['fp_limit'])
    r10 = run(mel477, can477, dx477, ben477, frac=0.10)
    check('лимит FP: 10% × 477 = 47', r10['fp_limit'] == 47, r10['fp_limit'])
    # абсолютный лимит приоритетнее доли
    ra = run([0.9], [0.1], ['MEL'], [False], frac=27 / 477.0, count=3)
    check('абсолютный лимит приоритетнее доли', ra['fp_limit'] == 3, ra['fp_limit'])

    # 2. известный оптимум: два MEL через mel-порог, два BCC через cancer-порог
    mel = [0.9, 0.8, 0.1, 0.1, 0.1, 0.1]
    can = [0.1, 0.1, 0.9, 0.8, 0.1, 0.1]
    dx = ['MEL', 'MEL', 'BCC', 'BCC', 'NEV', 'NEV']
    benign = [False, False, False, False, True, True]
    r = run(mel, can, dx, benign, frac=27 / 477.0)
    check('оптимум: mel_found=2, bcc_found=2, fp=0',
          r['mel_found'] == 2 and r['bcc_found'] == 2 and r['fp_benign'] == 0,
          f"mel={r['mel_found']} bcc={r['bcc_found']} fp={r['fp_benign']} "
          f"t1={r['mel_threshold']} t2={r['cancer_threshold']}")
    check('оптимум: оба порога конечные', r['mel_threshold'] is not None and r['cancer_threshold'] is not None)

    # 3. двойное срабатывание на одном доброкачественном снимке — FP один раз
    mel = [0.9, 0.9, 0.1]
    can = [0.1, 0.9, 0.1]
    dx = ['MEL', 'NEV', 'NEV']
    benign = [False, True, True]
    r = run(mel, can, dx, benign, count=1)
    # порог mel 0.9 ловит MEL и NEV0 (mel=0.9); порог cancer 0.9 ловит NEV0 (can=0.9)
    # NEV0 срабатывает по обоим, но должен считаться один раз
    check('двойное срабатывание: FP считается один раз', r['fp_benign'] == 1, r['fp_benign'])
    check('двойное срабатывание: mel найден', r['mel_found'] == 1, r['mel_found'])

    # 4. точная граница лимита: пара с FP==limit допустима, с FP>limit отклоняется
    #    mel: A=0.9, B=0.6, C=0.4; benign: Y=0.7, Z=0.45, X=0.5
    mel = [0.9, 0.6, 0.4, 0.7, 0.45, 0.5]
    can = [0.0] * 6
    dx = ['MEL', 'MEL', 'MEL', 'NEV', 'NEV', 'NEV']
    benign = [False, False, False, True, True, True]
    r = run(mel, can, dx, benign, count=1)
    # порог 0.6 -> MEL 2 (A,B), benign Y(0.7) => fp 1; порог 0.4 -> MEL 3, fp 2 (отклонён)
    check('точная граница: FP==1 допустима, mel_found=2',
          r['fp_benign'] == 1 and r['mel_found'] == 2 and r['valid'],
          f"mel={r['mel_found']} fp={r['fp_benign']}")
    check('точная граница: третий MEL (fp=2) не взят', r['mel_found'] == 2)

    # 5. вариант без срабатываний: поймать MEL нельзя без FP>0 при limit=0
    mel = [0.3, 0.5, 0.5]
    can = [0.1, 0.1, 0.1]
    dx = ['MEL', 'NEV', 'NEV']
    benign = [False, True, True]
    r = run(mel, can, dx, benign, count=0)
    check('без срабатываний: оба порога None, mel_found=0, fp=0',
          r['mel_threshold'] is None and r['cancer_threshold'] is None
          and r['mel_found'] == 0 and r['fp_benign'] == 0 and r['valid'],
          f"t1={r['mel_threshold']} t2={r['cancer_threshold']} mel={r['mel_found']}")

    # 6. повторяющиеся баллы: дубликаты сворачиваются, результат детерминирован
    mel = [0.5, 0.5, 0.5, 0.2]
    can = [0.1, 0.1, 0.1, 0.1]
    dx = ['MEL', 'MEL', 'NEV', 'NEV']
    benign = [False, False, True, True]
    r1 = run(mel, can, dx, benign, count=1)
    r2 = run(mel, can, dx, benign, count=1)
    check('повторяющиеся баллы: детерминированность', r1 == r2)
    check('повторяющиеся баллы: порог 0.5 ловит оба MEL с одним FP',
          r1['mel_found'] == 2 and r1['fp_benign'] == 1, r1['mel_found'])

    # 7. tie-break: при равных счётчиках предпочитается меньший порог (ловит ACK)
    mel = [0.9, 0.5]
    can = [0.9, 0.5]
    dx = ['MEL', 'ACK']
    benign = [False, False]
    r = run(mel, can, dx, benign, count=0)
    # mel 0.9 -> только MEL; mel 0.5 -> MEL+ACK (счётчики MEL/FP равны, ACK не в критериях)
    check('tie-break: меньший порог ловит ACK', r['mel_threshold'] == 0.5 and r['ack_flagged'] == 1,
          f"t1={r['mel_threshold']} ack={r['ack_flagged']}")

    # 8. совпадение с независимым перебором на случайных выборках
    rng = np.random.default_rng(7)
    mismatch = 0
    for _ in range(300):
        n = int(rng.integers(4, 12))
        # гарантируем MEL/BCC/SCC/NEV/SEK/ACK вперемешку
        pool = ['MEL', 'BCC', 'SCC', 'ACK', 'NEV', 'SEK']
        dx = list(rng.choice(pool, size=n, replace=True))
        benign = np.array([d in ('NEV', 'SEK') for d in dx])
        mel = rng.random(n)
        can = rng.random(n)
        # случайные повторы для проверки дедупликации
        mel = np.round(mel, 1)
        can = np.round(can, 1)
        bt = int(benign.sum())
        limit = int(np.floor(bt * 27 / 477 + 1e-9)) if bt else 0
        r = run(mel, can, dx, benign, count=limit)
        ref = reference(mel, can, dx, benign, limit)
        if (r['mel_found'], r['bcc_found'], r['scc_found'], r['fp_benign']) != ref:
            mismatch += 1
    check('совпадение с независимым перебором (300 случайных выборок)', mismatch == 0, mismatch)

    print('\nИТОГ:', 'ALL PASS' if ok else 'ЕСТЬ ОШИБКИ')
    return ok


class PhoneExperimentTest(unittest.TestCase):
    def test_threshold_selection(self):
        self.assertTrue(run_checks())


if __name__ == '__main__':
    unittest.main()
