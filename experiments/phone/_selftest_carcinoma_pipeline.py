# -*- coding: utf-8 -*-
"""
Самопроверка пересчёта (этап 3) на синтетическом прогоне.

Создаёт фейковые run_output (CSV + thresholds.json + config.json) по реальным
фолдам и прогоняет verify_carcinoma_run.py, чтобы убедиться, что пересчёт метрик
и сводок работает до появления настоящих результатов.

Запуск:  venv\\Scripts\\python.exe experiments/phone/_selftest_carcinoma_pipeline.py
"""

import json
import os
import shutil
import subprocess
import sys
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

BASE = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DATA = os.path.join(BASE, 'data', 'pad_ufes_20')
RUN = os.path.join(BASE, 'model', 'experiments', 'phone_carcinoma_v1', '_selftest_run')
SEED = 42
VARIANTS = ['multiclass', 'dualhead']
FOLDS = [0, 1, 2, 3, 4]

import phone_branches as pb


def main():
    shutil.rmtree(RUN, ignore_errors=True)
    os.makedirs(RUN, exist_ok=True)
    manifest = pd.read_csv(os.path.join(DATA, 'manifest.csv'))
    pf = pd.read_csv(os.path.join(DATA, 'patient_folds.csv'))
    m = manifest.merge(pf[['patient_id', 'group', 'fold']], on='patient_id', how='left')
    m['is_mel'] = (m['diagnostic'] == 'MEL').astype(int)
    rng = np.random.default_rng(7)

    thresholds = {}
    for fold in FOLDS:
        test = m[m['fold'] == fold].reset_index(drop=True)
        train = m[m['fold'] != fold].reset_index(drop=True)
        groups = train.groupby('group').agg(has_mel=('is_mel', 'max')).reset_index()
        tr, va = train_test_split(groups, test_size=0.2, stratify=groups['has_mel'], random_state=SEED)
        inner_val = train[train['group'].isin(va['group'])].reset_index(drop=True)
        for variant in VARIANTS:
            for split, part in (('inner_val', inner_val), ('test', test)):
                d = part.copy()
                d['variant'] = variant
                d['split'] = split
                d['mel_score'] = rng.random(len(d))
                d['cancer_score'] = rng.random(len(d))
                # сигнал чуть связан с диагнозом, чтобы метрики были не нулевые
                d.loc[d['diagnostic'] == 'MEL', 'mel_score'] += 0.35
                d.loc[d['diagnostic'].isin(['BCC', 'SCC']), 'cancer_score'] += 0.35
                d['mel_score'] = d['mel_score'].clip(0, 1)
                d['cancer_score'] = d['cancer_score'].clip(0, 1)
                d[pb.RESULTS_COLUMNS].to_csv(
                    os.path.join(RUN, f'{variant}_fold_{fold}_{split}.csv'), index=False)
            val = pd.read_csv(os.path.join(RUN, f'{variant}_fold_{fold}_inner_val.csv'))
            thresholds[f'{variant}_fold_{fold}'] = {
                'main': pb.select_two_thresholds(
                    val['mel_score'].to_numpy(), val['cancer_score'].to_numpy(),
                    val['diagnostic'].to_numpy(),
                    val['diagnostic'].isin(['NEV', 'SEK']).to_numpy(), fp_limit_frac=27 / 477),
                'alt_10pct': pb.select_two_thresholds(
                    val['mel_score'].to_numpy(), val['cancer_score'].to_numpy(),
                    val['diagnostic'].to_numpy(),
                    val['diagnostic'].isin(['NEV', 'SEK']).to_numpy(), fp_limit_frac=0.10),
            }

    json.dump(thresholds, open(os.path.join(RUN, 'thresholds.json'), 'w'), indent=2)
    json.dump({'experiment': 'selftest', 'variants': VARIANTS, 'folds': FOLDS},
              open(os.path.join(RUN, 'config.json'), 'w'), indent=2)

    print('Синтетический прогон создан:', RUN)
    r = subprocess.run([sys.executable, os.path.join(os.path.dirname(__file__), 'verify_carcinoma_run.py'), RUN],
                       capture_output=True, text=True, encoding='utf-8')
    print(r.stdout[-3000:])
    if r.returncode != 0:
        print('STDERR:', r.stderr[-2000:])
        raise SystemExit(1)
    out = json.load(open(os.path.join(RUN, 'recomputed_metrics.json'), encoding='utf-8'))
    ok = True
    for variant in VARIANTS:
        for wp in ('main', 'alt_10pct'):
            img = out['variants'][variant][wp]['by_image']
            les = out['variants'][variant][wp]['by_lesion']
            ok = ok and img['mel']['total'] == 52 and img['benign']['total'] == 477
            ok = ok and les['mel']['total'] == 36 and les['benign']['total'] == 413
            ok = ok and img['bcc']['n'] == 834 and img['scc']['n'] == 185
    print('\nСАМОПРОВЕРКА:', 'OK' if ok else 'ОШИБКА (знаменатели не совпали)')
    if os.environ.get('CARCINOMA_SELFTEST_KEEP') == '1':
        print('Каталог сохранён для проверки генератора отчёта:', RUN)
    else:
        shutil.rmtree(RUN, ignore_errors=True)
    raise SystemExit(0 if ok else 1)


if __name__ == '__main__':
    main()
