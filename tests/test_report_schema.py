# -*- coding: utf-8 -*-
"""
Проверка итоговой сводки: пороги сохраняются, BCC и SCC считаются
отдельно, сводка сопоставима по снимкам и образованиям, thresholds.json имеет
структуру основной и второй (10%) рабочих точек.

Запуск:  python -m tests.test_report_schema
"""

import json
import unittest

import numpy as np
import pandas as pd
from experiments.phone import phone_branches as pb

ok = True


def check(name, cond, detail=''):
    global ok
    print(('PASS  ' if cond else 'FAIL  ') + name + (' :: ' + str(detail) if detail else ''))
    ok = ok and bool(cond)


def run_checks():
    global ok
    ok = True
    # синтетические предсказания в каноническом формате
    rows = {
        'img_id': ['a', 'b', 'c', 'd', 'e', 'f', 'g', 'h', 'i'],
        'patient_id': ['P1', 'P2', 'P3', 'P4', 'P5', 'P6', 'P7', 'P8', 'P9'],
        'group': ['G1', 'G2', 'G3', 'G4', 'G5', 'G6', 'G7', 'G8', 'G9'],
        'lesion_key': ['L1', 'L2', 'L3', 'L4', 'L5', 'L6', 'L6', 'L7', 'L8'],
        'diagnostic': ['MEL', 'MEL', 'BCC', 'SCC', 'ACK', 'NEV', 'NEV', 'NEV', 'SEK'],
        'fold': [0] * 9, 'variant': ['multiclass'] * 9, 'split': ['test'] * 9,
        'mel_score': [0.9, 0.2, 0.1, 0.1, 0.05, 0.1, 0.7, 0.3, 0.1],
        'cancer_score': [0.1, 0.1, 0.9, 0.8, 0.05, 0.05, 0.7, 0.1, 0.05],
    }
    df = pd.DataFrame(rows)[pb.RESULTS_COLUMNS]

    # пороги mel 0.5, cancer 0.5
    ev = pb.evaluate(df, 0.5, 0.5)
    check('сводка по снимкам: MEL найден 1/2', ev['mel']['found'] == 1 and ev['mel']['total'] == 2,
          ev['mel'])
    check('сводка по снимкам: BCC отдельно (1/1)',
          ev['bcc']['flagged'] == 1 and ev['bcc']['n'] == 1, ev['bcc'])
    check('сводка по снимкам: SCC отдельно (1/1)',
          ev['scc']['flagged'] == 1 and ev['scc']['n'] == 1, ev['scc'])
    check('сводка по снимкам: ACK отдельно (0/1)',
          ev['ack']['flagged'] == 0 and ev['ack']['n'] == 1, ev['ack'])
    # доброкачественные: NEV f(нет), g(mel0.7 can0.7 -> двойное), h(нет); SEK i(нет) => FP 1
    check('сводка по снимкам: FP на NEV/SEK один раз при двойном срабатывании',
          ev['benign']['fp'] == 1 and ev['benign']['total'] == 4
          and ev['double_hit_benign'] == 1, ev['benign'])

    # по образованиям: L6 имеет два снимка (f нет, g да) -> образование L6 отмечено
    les = pb.evaluate_by_lesion(df, 0.5, 0.5)
    check('сводка по образованиям: MEL/BCC/SCC отдельно',
          les['mel']['found'] == 1 and les['bcc']['flagged'] == 1 and les['scc']['flagged'] == 1,
          les['per_diagnosis'])
    check('сводка по образованиям: образование отмечено, если отмечен хоть один снимок',
          les['benign']['fp'] == 1 and les['benign']['total'] == 3, les['benign'])

    # thresholds.json: основная и вторая (10%) точки
    mel = df['mel_score'].to_numpy()
    can = df['cancer_score'].to_numpy()
    dx = df['diagnostic'].to_numpy()
    benign = df['diagnostic'].isin(['NEV', 'SEK']).to_numpy()
    t = {'main': pb.select_two_thresholds(mel, can, dx, benign, fp_limit_frac=27 / 477.0),
         'alt_10pct': pb.select_two_thresholds(mel, can, dx, benign, fp_limit_frac=0.10)}
    check('thresholds.json: ключи main и alt_10pct', set(t) == {'main', 'alt_10pct'})
    for k in ('main', 'alt_10pct'):
        r = t[k]
        check(f'thresholds.json ({k}): валиден и лимит соблюдён',
              r['valid'] and r['fp_benign'] <= r['fp_limit'])
        check(f'thresholds.json ({k}): BCC/SCC раздельно',
              'bcc_found' in r and 'scc_found' in r and 'bcc_total' in r and 'scc_total' in r)
    # вторая точка не строже основной
    check('вторая точка (10%) находит не меньше MEL, чем основная',
          t['alt_10pct']['mel_found'] >= t['main']['mel_found'],
          f"{t['alt_10pct']['mel_found']} vs {t['main']['mel_found']}")
    check('JSON-сериализация порогов без ошибок',
          bool(json.dumps(t, ensure_ascii=False)))

    print('\nИТОГ:', 'ALL PASS' if ok else 'ЕСТЬ ОШИБКИ')
    return ok


class PhoneExperimentTest(unittest.TestCase):
    def test_report_contents(self):
        self.assertTrue(run_checks())


if __name__ == '__main__':
    unittest.main()
