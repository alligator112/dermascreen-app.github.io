# -*- coding: utf-8 -*-
"""
Сверка подготовки нового эксперимента с прежним протоколом.

Проверяет, что внутреннее деление и отложенные фолды совпадают с прогоном
phone_cv_v3 (fold_results.json), а встроенная в ноутбук проверка базовых
метрик даёт ожидаемые числа.

Запуск:  venv\\Scripts\\python.exe experiments/phone/verify_carcinoma_setup.py
"""

import json
import os
import pandas as pd
from sklearn.model_selection import train_test_split

BASE = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DATA = os.path.join(BASE, 'data', 'pad_ufes_20')
PHONE = os.path.join(BASE, 'model', 'experiments', 'phone_melanoma')
SEED = 42

ok = True


def check(name, cond, detail=''):
    global ok
    print(('PASS  ' if cond else 'FAIL  ') + name + (' :: ' + str(detail) if detail else ''))
    ok = ok and bool(cond)


def main():
    manifest = pd.read_csv(os.path.join(DATA, 'manifest.csv'))
    pf = pd.read_csv(os.path.join(DATA, 'patient_folds.csv'))
    base = pd.read_csv(os.path.join(DATA, 'baselines.csv'))
    ref = json.load(open(os.path.join(PHONE, 'phone_cv_v3_colab', 'fold_results.json')))

    m = manifest.merge(pf[['patient_id', 'group', 'fold']], on='patient_id', how='left',
                       validate='many_to_one')
    m = m.merge(base, on='img_id', how='left', validate='one_to_one')
    m['is_mel'] = (m['diagnostic'] == 'MEL').astype(int)
    m['is_benign'] = m['diagnostic'].isin(['NEV', 'SEK'])

    print('=' * 72)
    print('СВЕРКА ПОДГОТОВКИ С ПРЕЖНИМ ПРОТОКОЛОМ')
    print('=' * 72)

    # --- базовые метрики, как в ноутбуке ---
    is_mel, is_benign = m['is_mel'] == 1, m['is_benign']
    checks = {
        'mel_total': int(is_mel.sum()), 'benign_total': int(is_benign.sum()),
        'mel4_missed': int((is_mel & ~m['mel4_flag'].astype(bool)).sum()),
        'mel4_fp': int((is_benign & m['mel4_flag'].astype(bool)).sum()),
        'prev_missed': int((is_mel & ~m['prev_net_flag'].astype(bool)).sum()),
        'prev_fp': int((is_benign & m['prev_net_flag'].astype(bool)).sum()),
        'prev_bcc': int(((m['diagnostic'] == 'BCC') & m['prev_net_flag'].astype(bool)).sum()),
        'prev_scc': int(((m['diagnostic'] == 'SCC') & m['prev_net_flag'].astype(bool)).sum()),
    }
    expected = {'mel_total': 52, 'benign_total': 477, 'mel4_missed': 39, 'mel4_fp': 20,
                'prev_missed': 31, 'prev_fp': 27, 'prev_bcc': 5, 'prev_scc': 1}
    check('базовые метрики (как в ноутбуке)', checks == expected, checks)

    # --- внутреннее деление и отложенные фолды ---
    for fold in range(5):
        test = m[m['fold'] == fold].reset_index(drop=True)
        train = m[m['fold'] != fold].reset_index(drop=True)
        groups = train.groupby('group').agg(has_mel=('is_mel', 'max')).reset_index()
        tr, va = train_test_split(groups, test_size=0.2, stratify=groups['has_mel'], random_state=SEED)
        inner_train = train[train['group'].isin(tr['group'])]
        inner_val = train[train['group'].isin(va['group'])]
        got = {'inner_train': len(inner_train), 'inner_val': len(inner_val),
               'inner_val_mel': int(inner_val['is_mel'].sum()),
               'test': len(test), 'test_mel': int(test['is_mel'].sum()),
               'test_benign': int(test['is_benign'].sum())}
        want = {k: ref[str(fold)][k] for k in got}
        check(f'fold {fold}: деление совпадает с phone_cv_v3', got == want,
              '' if got == want else f'{got} != {want}')

    # --- группы и образования не пересекают фолды ---
    check('группа не пересекает фолды', m.groupby('group')['fold'].nunique().max() == 1)
    check('образование не пересекает фолды', m.groupby('lesion_key')['fold'].nunique().max() == 1)
    check('пациент не пересекает фолды', m.groupby('patient_id')['fold'].nunique().max() == 1)
    check('фолды покрывают все 2 271 снимок', int(m['fold'].value_counts().sum()) == 2271)

    print('\nИТОГ:', 'ALL PASS' if ok else 'ЕСТЬ РАСХОЖДЕНИЯ')
    raise SystemExit(0 if ok else 1)


if __name__ == '__main__':
    main()
