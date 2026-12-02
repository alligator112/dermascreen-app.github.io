# -*- coding: utf-8 -*-
"""
Сверка данных и базовых моделей нового эксперимента.

Проверяет, что очищенный манифест, прежние фолды и CSV предсказаний обеих
базовых моделей совпадают по снимкам; воспроизводит знаменатели 52 MEL и
477 NEV/SEK и метрики базовых моделей; для прежней MobileNetV2 выписывает
срабатывания BCC и SCC по отдельности.

Запуск:  venv\\Scripts\\python.exe experiments/phone/verify_baselines_v2.py
"""

import json
import os
import numpy as np
import pandas as pd

BASE = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DATA = os.path.join(BASE, 'data', 'pad_ufes_20')
PHONE = os.path.join(BASE, 'model', 'experiments', 'phone_melanoma')
OUT_DIR = os.path.join(BASE, 'model', 'experiments', 'phone_carcinoma_v1')
MEL4_THRESHOLD = 0.6230511665344238
BENIGN = {'NEV', 'SEK'}
DX = ['MEL', 'BCC', 'SCC', 'ACK', 'NEV', 'SEK']

ok = True


def check(name, cond, detail=''):
    global ok
    print(('PASS  ' if cond else 'FAIL  ') + name + (' :: ' + str(detail) if detail else ''))
    ok = ok and bool(cond)


def metrics(df, pred_col):
    is_mel = df['diagnostic'] == 'MEL'
    is_benign = df['diagnostic'].isin(BENIGN)
    out = {}
    for dx in DX:
        sub = df[df['diagnostic'] == dx]
        out[dx] = {'n': int(len(sub)), 'flagged': int((sub[pred_col]).sum())}
    res = {
        'per_diagnosis': out,
        'mel': {'found': int((is_mel & df[pred_col]).sum()), 'total': int(is_mel.sum())},
        'benign': {'fp': int((is_benign & df[pred_col]).sum()), 'total': int(is_benign.sum())},
    }
    res['mel']['missed'] = res['mel']['total'] - res['mel']['found']
    res['bcc_scc'] = {'found': out['BCC']['flagged'] + out['SCC']['flagged'],
                      'total': out['BCC']['n'] + out['SCC']['n']}
    return res


def by_lesion(df, pred_col, score_col):
    agg = df.groupby('lesion_key', as_index=False).agg({
        'diagnostic': 'first', 'patient_id': 'first',
        pred_col: 'max', score_col: 'max'})
    return metrics(agg, pred_col)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    manifest = pd.read_csv(os.path.join(DATA, 'manifest.csv'))
    folds = pd.read_csv(os.path.join(DATA, 'patient_folds.csv'))
    m4 = pd.read_csv(os.path.join(PHONE, 'mel4_pad_ufes_reference', 'predictions.csv'))
    net = pd.read_csv(os.path.join(PHONE, 'phone_cv_v3_colab', 'all_fold_predictions.csv'))
    fold_res = json.load(open(os.path.join(PHONE, 'phone_cv_v3_colab', 'fold_results.json')))

    print('=' * 74)
    print('СВЕРКА ДАННЫХ И БАЗОВЫХ МОДЕЛЕЙ')
    print('=' * 74)

    # --- состав манифеста ---
    check('манифест: 2 271 уникальный img_id', len(manifest) == 2271 == manifest['img_id'].nunique(),
          len(manifest))
    check('фолды покрывают всех пациентов', set(manifest['patient_id']) == set(folds['patient_id']))
    check('группа не пересекает фолды', folds.groupby('group')['fold'].nunique().max() == 1)

    # --- совпадение по снимкам обеих базовых моделей ---
    ids = set(manifest['img_id'])
    check('MEL 4: те же 2 271 снимок', set(m4['img_id']) == ids and len(m4) == 2271)
    check('MobileNetV2: те же 2 271 снимок', set(net['img_id']) == ids and len(net) == 2271)
    check('MEL 4 и MobileNetV2 совпадают по img_id', set(m4['img_id']) == set(net['img_id']))

    # --- фолды в CSV новой модели соответствуют patient_folds ---
    fold_map = folds.set_index('patient_id')['fold']
    check('MobileNetV2: снимок в своём фолде',
          (net['patient_id'].map(fold_map) == net['fold']).all())

    # --- знаменатели ---
    mel_n = int((manifest['diagnostic'] == 'MEL').sum())
    benign_n = int(manifest['diagnostic'].isin(BENIGN).sum())
    check('52 снимка MEL', mel_n == 52, mel_n)
    check('477 снимков NEV+SEK', benign_n == 477, benign_n)
    mf_dx = manifest.set_index('img_id')['diagnostic']
    check('диагнозы совпадают в трёх источниках',
          bool((mf_dx == m4.set_index('img_id')['diagnostic'].reindex(mf_dx.index)).all()
               and (mf_dx == net.set_index('img_id')['diagnostic'].reindex(mf_dx.index)).all()))

    # --- пересчёт предсказаний базовых моделей ---
    m4_pred = m4['score'].to_numpy() >= MEL4_THRESHOLD
    thr = net['fold'].map({int(k): v['threshold'] for k, v in fold_res.items()})
    net_pred = net['score'].to_numpy() >= thr.to_numpy()

    m4_rs = metrics(m4.assign(pred=m4_pred), 'pred')
    net_rs = metrics(net.assign(pred=net_pred), 'pred')
    m4_ls = by_lesion(m4.assign(pred=m4_pred), 'pred', 'score')
    net_ls = by_lesion(net.assign(pred=net_pred), 'pred', 'score')

    check('MEL 4: 39/52 пропусков по снимкам', m4_rs['mel']['missed'] == 39, m4_rs['mel'])
    check('MEL 4: 20/477 ложных по снимкам', m4_rs['benign']['fp'] == 20, m4_rs['benign'])
    check('MobileNetV2: 31/52 пропусков по снимкам', net_rs['mel']['missed'] == 31, net_rs['mel'])
    check('MobileNetV2: 27/477 ложных по снимкам', net_rs['benign']['fp'] == 27, net_rs['benign'])
    check('MEL 4: 26/36 и 18/413 по образованиям',
          m4_ls['mel']['missed'] == 26 and m4_ls['benign']['fp'] == 18, m4_ls['mel'])
    check('MobileNetV2: 17/36 и 26/413 по образованиям',
          net_ls['mel']['missed'] == 17 and net_ls['benign']['fp'] == 26, net_ls['mel'])
    check('MobileNetV2: BCC+SCC суммарно 6/1019',
          net_rs['bcc_scc']['found'] == 6 and net_rs['bcc_scc']['total'] == 1019,
          net_rs['bcc_scc'])
    check('MEL 4: BCC+SCC суммарно 299/1019',
          m4_rs['bcc_scc']['found'] == 299, m4_rs['bcc_scc'])

    # --- итог ---
    summary = {
        'manifest_images': int(len(manifest)),
        'manifest_sha256': None,
        'denominators': {'mel': mel_n, 'benign': benign_n,
                         'bcc': int((manifest['diagnostic'] == 'BCC').sum()),
                         'scc': int((manifest['diagnostic'] == 'SCC').sum()),
                         'ack': int((manifest['diagnostic'] == 'ACK').sum())},
        'mel4': {'by_image': m4_rs, 'by_lesion': m4_ls, 'threshold': MEL4_THRESHOLD},
        'mobilenet_mel': {'by_image': net_rs, 'by_lesion': net_ls,
                          'fold_thresholds': {int(k): v['threshold'] for k, v in fold_res.items()}},
        'prev_net_bcc_scc_by_image': {
            'BCC': net_rs['per_diagnosis']['BCC'], 'SCC': net_rs['per_diagnosis']['SCC']},
        'verified': bool(ok),
    }
    import hashlib
    with open(os.path.join(DATA, 'manifest.csv'), 'rb') as f:
        summary['manifest_sha256'] = hashlib.file_digest(f, 'sha256').hexdigest()
    with open(os.path.join(OUT_DIR, 'baseline_check.json'), 'w', encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print('\nBASELINE (по снимкам):')
    print('%-14s %s %s %s' % ('модель', 'MEL пропуск', 'FP NEV/SEK', 'BCC/SCC'))
    for name, m in (('MEL 4', m4_rs), ('MobileNetV2', net_rs)):
        print('%-14s %-12s %-12s %s' % (
            name,
            f"{m['mel']['missed']}/{m['mel']['total']}",
            f"{m['benign']['fp']}/{m['benign']['total']}",
            f"{m['per_diagnosis']['BCC']['flagged']}/{m['per_diagnosis']['BCC']['n']} BCC, "
            f"{m['per_diagnosis']['SCC']['flagged']}/{m['per_diagnosis']['SCC']['n']} SCC"))
    print('\nBASELINE (по образованиям):')
    for name, m in (('MEL 4', m4_ls), ('MobileNetV2', net_ls)):
        print('%-14s MEL %s, FP %s, BCC %s, SCC %s' % (
            name, f"{m['mel']['missed']}/{m['mel']['total']}",
            f"{m['benign']['fp']}/{m['benign']['total']}",
            f"{m['per_diagnosis']['BCC']['flagged']}/{m['per_diagnosis']['BCC']['n']}",
            f"{m['per_diagnosis']['SCC']['flagged']}/{m['per_diagnosis']['SCC']['n']}"))
    print('\nИТОГ:', 'ALL PASS' if ok else 'ЕСТЬ РАСХОЖДЕНИЯ')
    print('Сохранено:', os.path.join(OUT_DIR, 'baseline_check.json'))
    raise SystemExit(0 if ok else 1)


if __name__ == '__main__':
    main()
