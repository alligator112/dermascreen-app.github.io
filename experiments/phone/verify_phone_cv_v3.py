# -*- coding: utf-8 -*-
"""
Независимый пересчёт метрик прогона phone_cv_v3 из all_fold_predictions.csv.

Проверки:
- 2 271 уникальный img_id, совпадение с manifest.csv;
- каждый снимок в своём отложенном фолде (patient_folds.csv);
- знаменатели: 52 снимка MEL, 477 доброкачественных (NEV+SEK);
- pred == (score >= threshold фолда); mel4 flagged == (mel4_score >= 0.6230511665344238);
- сверка с summary.json;
- MEL 4 эталон: 39/52 пропусков и 20/477 ложных (по снимкам), 26/36 и 18/413 (по образованиям).

Запуск:  venv\\Scripts\\python.exe experiments/phone/verify_phone_cv_v3.py
"""

import json
import os
import numpy as np
import pandas as pd

BASE = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
RUN = os.path.join(BASE, 'model', 'experiments', 'phone_melanoma', 'phone_cv_v3_colab')
DATA = os.path.join(BASE, 'data', 'pad_ufes_20')
MEL4_THRESHOLD = 0.6230511665344238
BENIGN = {'NEV', 'SEK'}
SKIN_CANCER = {'BCC', 'SCC'}

ok = True


def check(name, cond, detail=''):
    global ok
    print(('PASS  ' if cond else 'FAIL  ') + name + (' :: ' + str(detail) if detail else ''))
    ok = ok and bool(cond)


def bootstrap_ci(metric_fn, df, n_boot=2000, seed=42):
    """Кластерный бутстреп по пациентам с кратностью (пациент может попасть >1 раз)."""
    patients = df['patient_id'].unique()
    idx_by_patient = {p: df.index[df['patient_id'] == p].to_numpy() for p in patients}
    rng = np.random.default_rng(seed)
    stats = []
    for _ in range(n_boot):
        sampled = rng.choice(patients, size=len(patients), replace=True)
        rows = np.concatenate([idx_by_patient[p] for p in sampled])
        stats.append(metric_fn(df.loc[rows]))
    return float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))


def main():
    preds = pd.read_csv(os.path.join(RUN, 'all_fold_predictions.csv'))
    folds = json.load(open(os.path.join(RUN, 'fold_results.json')))
    summary = json.load(open(os.path.join(RUN, 'summary.json')))
    manifest = pd.read_csv(os.path.join(DATA, 'manifest.csv'))
    pf = pd.read_csv(os.path.join(DATA, 'patient_folds.csv'))
    mel4_ref = pd.read_csv(os.path.join(BASE, 'model', 'experiments', 'phone_melanoma',
                                        'mel4_pad_ufes_reference', 'predictions.csv'))

    print('=' * 72)
    print('ПЕРЕСЧЁТ ИЗ CSV')
    print('=' * 72)

    # --- 1. состав и фолды ---
    check('ровно 2 271 уникальный img_id', preds['img_id'].nunique() == 2271 == len(preds),
          preds['img_id'].nunique())
    check('img_id совпадают с manifest.csv',
          set(preds['img_id']) == set(manifest['img_id']),
          len(set(preds['img_id']) ^ set(manifest['img_id'])))
    pf_map = pf.set_index('patient_id')['fold']
    fold_ok = (preds['patient_id'].map(pf_map) == preds['fold']).all()
    check('каждый снимок в своём отложенном фолде', fold_ok)

    # --- 2. знаменатели ---
    mel_n = int((preds['diagnostic'] == 'MEL').sum())
    benign_n = int(preds['diagnostic'].isin(BENIGN).sum())
    check('52 снимка меланомы', mel_n == 52, mel_n)
    check('477 доброкачественных (NEV+SEK)', benign_n == 477, benign_n)

    # --- 3. пороги и решения ---
    thr = preds['fold'].map({int(k): v['threshold'] for k, v in folds.items()})
    recomputed_pred = (preds['score'] >= thr)
    check('pred == (score >= порог фолда)', bool((recomputed_pred == preds['pred']).all()),
          int((recomputed_pred != preds['pred']).sum()))
    re_mel4 = preds['mel4_score'] >= MEL4_THRESHOLD
    check('mel4_score >= 0.623 даёт то же, что эталон',
          bool((re_mel4 == (mel4_ref.set_index('img_id').loc[preds['img_id'], 'flagged'].to_numpy())).all()))

    # --- 4. метрики по снимкам ---
    def by_image(sub, pred_col):
        mel = sub[sub['diagnostic'] == 'MEL']
        benign = sub[sub['diagnostic'].isin(BENIGN)]
        return {
            'mel_found': int((sub[pred_col] & (sub['diagnostic'] == 'MEL')).sum()),
            'mel_total': int(len(mel)),
            'fp_benign': int((sub[pred_col] & sub['diagnostic'].isin(BENIGN)).sum()),
            'benign_total': int(len(benign)),
            'bcc_scc_flagged': int((sub[pred_col] & sub['diagnostic'].isin(SKIN_CANCER)).sum()),
            'bcc_scc_total': int(sub['diagnostic'].isin(SKIN_CANCER).sum()),
            'ack_flagged': int((sub[pred_col] & (sub['diagnostic'] == 'ACK')).sum()),
            'ack_total': int((sub['diagnostic'] == 'ACK').sum()),
        }

    m4_img = by_image(preds, 'mel4_pred') if 'mel4_pred' in preds else by_image(
        preds.assign(mel4_pred=re_mel4), 'mel4_pred')
    new_img = by_image(preds, 'pred')

    check('MEL 4 по снимкам: 39/52 пропусков и 20/477 ложных',
          m4_img['mel_total'] - m4_img['mel_found'] == 39 and m4_img['fp_benign'] == 20,
          f"найдено {m4_img['mel_found']}, FP {m4_img['fp_benign']}")

    # --- 5. метрики по образованиям (lesion_key, отмечено если хоть один снимок) ---
    agg = preds.groupby('lesion_key', as_index=False).agg({
        'diagnostic': 'first', 'is_mel': 'max', 'is_benign': 'max', 'is_skin_cancer': 'max',
        'pred': 'max', 'mel4_score': 'max', 'patient_id': 'first'})
    agg['mel4_pred'] = agg['mel4_score'] >= MEL4_THRESHOLD

    def by_lesion(sub, pred_col):
        mel = sub[sub['diagnostic'] == 'MEL']
        benign = sub[sub['diagnostic'].isin(BENIGN)]
        return {
            'mel_found': int((sub[pred_col] & (sub['diagnostic'] == 'MEL')).sum()),
            'mel_total': int(len(mel)),
            'fp_benign': int((sub[pred_col] & sub['diagnostic'].isin(BENIGN)).sum()),
            'benign_total': int(len(benign)),
            'bcc_scc_flagged': int((sub[pred_col] & sub['diagnostic'].isin(SKIN_CANCER)).sum()),
            'bcc_scc_total': int(sub['diagnostic'].isin(SKIN_CANCER).sum()),
            'ack_flagged': int((sub[pred_col] & (sub['diagnostic'] == 'ACK')).sum()),
            'ack_total': int((sub['diagnostic'] == 'ACK').sum()),
        }

    m4_les = by_lesion(agg, 'mel4_pred')
    new_les = by_lesion(agg, 'pred')
    check('MEL 4 по образованиям: 26/36 пропусков и 18/413 ложных',
          m4_les['mel_total'] - m4_les['mel_found'] == 26 and m4_les['fp_benign'] == 18,
          f"найдено {m4_les['mel_found']}, FP {m4_les['fp_benign']}")

    # --- 6. сверка с summary.json ---
    s_img = summary['new_by_image']
    check('новая модель по снимкам совпадает с summary',
          s_img['mel_found'] == new_img['mel_found'] and s_img['fp_benign'] == new_img['fp_benign'],
          f"{new_img['mel_found']}/{s_img['mel_found']}, {new_img['fp_benign']}/{s_img['fp_benign']}")
    s_les = summary['new_by_lesion']
    check('новая модель по образованиям совпадает с summary',
          s_les['mel_found'] == new_les['mel_found'] and s_les['fp_benign'] == new_les['fp_benign'],
          f"{new_les['mel_found']}/{s_les['mel_found']}, {new_les['fp_benign']}/{s_les['fp_benign']}")
    check('MEL 4 по снимкам совпадает с summary',
          summary['mel4_by_image']['mel_found'] == m4_img['mel_found'] and
          summary['mel4_by_image']['fp_benign'] == m4_img['fp_benign'])

    # --- 7. по каждому диагнозу отдельно ---
    per_dx_m4 = {dx: int((preds['diagnostic'] == dx).sum()) for dx in
                 ['MEL', 'BCC', 'SCC', 'ACK', 'NEV', 'SEK']}
    per_dx_m4_flagged = {dx: int((re_mel4 & (preds['diagnostic'] == dx)).sum()) for dx in per_dx_m4}
    per_dx_new_flagged = {dx: int((preds['pred'] & (preds['diagnostic'] == dx)).sum()) for dx in per_dx_m4}

    # --- 8. CI (кластерный бутстреп по пациентам) ---
    d1 = preds.assign(_m=re_mel4)
    ci_m4 = (bootstrap_ci(lambda s: (s['_m'] & (s['diagnostic'] == 'MEL')).sum() /
                                    max((s['diagnostic'] == 'MEL').sum(), 1), d1),
             bootstrap_ci(lambda s: (s['_m'] & s['diagnostic'].isin(BENIGN)).sum() /
                                    max(s['diagnostic'].isin(BENIGN).sum(), 1), d1))
    d2 = preds.assign(_m=preds['pred'])
    ci_new = (bootstrap_ci(lambda s: (s['_m'] & (s['diagnostic'] == 'MEL')).sum() /
                                     max((s['diagnostic'] == 'MEL').sum(), 1), d2),
              bootstrap_ci(lambda s: (s['_m'] & s['diagnostic'].isin(BENIGN)).sum() /
                                     max(s['diagnostic'].isin(BENIGN).sum(), 1), d2))

    # --- сохранение ---
    result = {
        'verified': bool(ok),
        'n_images': int(len(preds)), 'n_lesions': int(preds['lesion_key'].nunique()),
        'mel_images': mel_n, 'benign_images': benign_n,
        'fold_thresholds': {int(k): v['threshold'] for k, v in folds.items()},
        'by_image': {'mel4': m4_img, 'new': new_img},
        'by_lesion': {'mel4': m4_les, 'new': new_les},
        'per_diagnosis_images': per_dx_m4,
        'mel4_flagged_by_dx': per_dx_m4_flagged,
        'new_flagged_by_dx': per_dx_new_flagged,
        'ci_by_image': {'mel4_sens': ci_m4[0], 'mel4_fp': ci_m4[1],
                        'new_sens': ci_new[0], 'new_fp': ci_new[1]},
    }
    with open(os.path.join(RUN, 'recomputed_metrics.json'), 'w', encoding='utf-8') as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    # --- печать таблиц ---
    print('\nПО СНИМКАМ (n=%d, MEL=%d, доброкач=%d)' % (len(preds), mel_n, benign_n))
    print('%-14s %10s %10s %10s' % ('модель', 'пропуски', 'ложные', 'BCC+SCC'))
    for name, m in [('MEL 4', m4_img), ('новая', new_img)]:
        print('%-14s %10s %10s %10s' % (name, f"{m['mel_total'] - m['mel_found']}/{m['mel_total']}",
                                        f"{m['fp_benign']}/{m['benign_total']}",
                                        f"{m['bcc_scc_flagged']}/{m['bcc_scc_total']}"))

    print('\nПО ОБРАЗОВАНИЯМ (n=%d, MEL=%d, доброкач=%d)' % (len(agg), m4_les['mel_total'], m4_les['benign_total']))
    print('%-14s %10s %10s %10s' % ('модель', 'пропуски', 'ложные', 'BCC+SCC'))
    for name, m in [('MEL 4', m4_les), ('новая', new_les)]:
        print('%-14s %10s %10s %10s' % (name, f"{m['mel_total'] - m['mel_found']}/{m['mel_total']}",
                                        f"{m['fp_benign']}/{m['benign_total']}",
                                        f"{m['bcc_scc_flagged']}/{m['bcc_scc_total']}"))

    print('\nПО ДИАГНОЗАМ (снимки): всего / отмечено MEL4 / отмечено новая')
    for dx in per_dx_m4:
        print('  %-5s %5d / %5d / %5d' % (dx, per_dx_m4[dx], per_dx_m4_flagged[dx], per_dx_new_flagged[dx]))

    print('\nCI 95%% (бутстреп по пациентам): MEL4 чувств. %s, FP %s | новая чувств. %s, FP %s'
          % (tuple(round(x, 3) for x in ci_m4[0]), tuple(round(x, 3) for x in ci_m4[1]),
             tuple(round(x, 3) for x in ci_new[0]), tuple(round(x, 3) for x in ci_new[1])))
    print('\nИТОГ:', 'ALL PASS' if ok else 'ЕСТЬ РАСХОЖДЕНИЯ')
    print('Сохранено:', os.path.join(RUN, 'recomputed_metrics.json'))
    raise SystemExit(0 if ok else 1)


if __name__ == '__main__':
    main()
