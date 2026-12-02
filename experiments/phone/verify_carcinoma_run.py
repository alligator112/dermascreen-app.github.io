# -*- coding: utf-8 -*-
"""
Пересчёт результатов прогона phone_carcinoma_v1 из CSV.

Читает run_output: {variant}_fold_{f}_inner_val.csv, {variant}_fold_{f}_test.csv,
thresholds.json; применяет пороги каждого фолда (main и alt_10pct) к его отложенным
снимкам; считает по общему сигналу MEL / BCC / SCC / ACK / NEV / SEK по снимкам и
образованиям, сравнение с MEL 4 и прежней MobileNetV2 на тех же строках, 95% CI
пересэмплированием по группам пациентов.

Запуск:  venv\\Scripts\\python.exe experiments/phone/verify_carcinoma_run.py [run_dir]
"""

import json
import os
import sys
import numpy as np
import pandas as pd

BASE = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DATA = os.path.join(BASE, 'data', 'pad_ufes_20')
PHONE = os.path.join(BASE, 'model', 'experiments', 'phone_melanoma')
OUT = os.path.join(BASE, 'model', 'experiments', 'phone_carcinoma_v1')
VARIANTS = ['multiclass', 'dualhead']
FOLDS = [0, 1, 2, 3, 4]
BENIGN = {'NEV', 'SEK'}
MEL4_THRESHOLD = 0.6230511665344238
DX = ['MEL', 'BCC', 'SCC', 'ACK', 'NEV', 'SEK']


def load_run(run_dir):
    config = json.load(open(os.path.join(run_dir, 'config.json'), encoding='utf-8'))
    thresholds = json.load(open(os.path.join(run_dir, 'thresholds.json'), encoding='utf-8'))
    frames = []
    for variant in VARIANTS:
        for fold in FOLDS:
            for split in ('inner_val', 'test'):
                p = os.path.join(run_dir, f'{variant}_fold_{fold}_{split}.csv')
                if not os.path.exists(p):
                    raise FileNotFoundError(p)
                d = pd.read_csv(p)
                d['variant'] = variant
                d['fold'] = fold
                d['split'] = split
                frames.append(d)
    return config, thresholds, pd.concat(frames, ignore_index=True)


def metrics_from_signal(df, signal_col):
    per_dx = {}
    for dx in DX:
        sub = df[df['diagnostic'] == dx]
        per_dx[dx] = {'n': int(len(sub)), 'flagged': int(sub[signal_col].sum())}
    is_mel = df['diagnostic'] == 'MEL'
    is_benign = df['diagnostic'].isin(BENIGN)
    return {
        'mel': {'found': int((is_mel & df[signal_col]).sum()), 'total': int(is_mel.sum())},
        'benign': {'fp': int((is_benign & df[signal_col]).sum()), 'total': int(is_benign.sum())},
        'bcc': per_dx['BCC'], 'scc': per_dx['SCC'], 'ack': per_dx['ACK'],
        'nev': per_dx['NEV'], 'sek': per_dx['SEK'],
        'per_diagnosis': per_dx,
    }


def cluster_ci(df, signal_col, mask_col, n_boot=2000, seed=42):
    """Доля срабатываний на подмножестве (mask_col) с 95% CI по группам пациентов."""
    sub = df[df[mask_col]].copy()
    units = sub.groupby('group')[signal_col].agg(['sum', 'count']).to_numpy()
    rng = np.random.default_rng(seed)
    stats = []
    for _ in range(n_boot):
        idx = rng.integers(len(units), size=len(units))
        num = units[idx, 0].sum()
        den = units[idx, 1].sum()
        if den:
            stats.append(num / den)
    lo, hi = np.percentile(stats, [2.5, 97.5])
    return float(lo), float(hi)


def main():
    run_dir = sys.argv[1] if len(sys.argv) > 1 else OUT
    if not os.path.exists(os.path.join(run_dir, 'thresholds.json')):
        raise SystemExit(f'Нет thresholds.json в {run_dir} — сначала выполните прогон в Colab.')
    config, thresholds, df = load_run(run_dir)
    print('Прогон:', run_dir, '| снимков:', len(df), '| варианты:', VARIANTS)

    base = pd.read_csv(os.path.join(DATA, 'baselines.csv'))
    base['mel4_signal'] = base['mel4_score'] >= MEL4_THRESHOLD
    base['prev_signal'] = base['prev_net_flag'].astype(bool)
    base = base[['img_id', 'mel4_signal', 'prev_signal', 'mel4_score', 'prev_net_score']]
    df = df.merge(base, on='img_id', how='left', validate='many_to_one')
    if df[['mel4_signal', 'prev_signal']].isna().any().any():
        raise ValueError('Не хватает баллов базовых моделей на части снимков.')

    out = {'config': config, 'variants': {}}
    signal_rows = []
    for variant in VARIANTS:
        v = df[df['variant'] == variant]
        out['variants'][variant] = {}
        for wp in ('main', 'alt_10pct'):
            test = v[v['split'] == 'test'].copy()
            # порог каждого фолда — из его же фолда
            thr_mel = test['fold'].map({f: thresholds[f'{variant}_fold_{f}'][wp]['mel_threshold'] for f in FOLDS})
            thr_can = test['fold'].map({f: thresholds[f'{variant}_fold_{f}'][wp]['cancer_threshold'] for f in FOLDS})
            signal = test['mel_score'].ge(thr_mel.fillna(np.inf)) | test['cancer_score'].ge(thr_can.fillna(np.inf))
            test['signal'] = signal
            img = metrics_from_signal(test, 'signal')
            agg = test.groupby('lesion_key', as_index=False).agg({
                'diagnostic': 'first', 'patient_id': 'first', 'group': 'first',
                'signal': 'max', 'mel4_signal': 'max', 'prev_signal': 'max'})
            les = metrics_from_signal(agg, 'signal')
            img['ci_mel_sens'] = cluster_ci(
                test.assign(_m=test['diagnostic'] == 'MEL'), 'signal', '_m')
            img['ci_fp'] = cluster_ci(
                test.assign(_b=test['diagnostic'].isin(BENIGN)), 'signal', '_b')
            img['mel4'] = metrics_from_signal(test, 'mel4_signal')
            img['prev'] = metrics_from_signal(test, 'prev_signal')
            les['mel4'] = metrics_from_signal(agg, 'mel4_signal')
            les['prev'] = metrics_from_signal(agg, 'prev_signal')
            # парное сравнение на тех же снимках
            paired = {}
            for name in ('mel4', 'prev'):
                base = test[name + '_signal'].astype(bool)
                new = test['signal'].astype(bool)
                is_mel = test['diagnostic'] == 'MEL'
                is_ben = test['diagnostic'].isin(BENIGN)
                paired[name] = {
                    'mel_gained': int((is_mel & ~base & new).sum()),
                    'mel_lost': int((is_mel & base & ~new).sum()),
                    'benign_gained': int((is_ben & ~base & new).sum()),
                    'benign_lost': int((is_ben & base & ~new).sum()),
                    'bcc_gained': int(((test['diagnostic'] == 'BCC') & ~base & new).sum()),
                    'bcc_lost': int(((test['diagnostic'] == 'BCC') & base & ~new).sum()),
                    'scc_gained': int(((test['diagnostic'] == 'SCC') & ~base & new).sum()),
                    'scc_lost': int(((test['diagnostic'] == 'SCC') & base & ~new).sum()),
                }
            out['variants'][variant][wp] = {'by_image': img, 'by_lesion': les, 'paired': paired}
            t = {f: thresholds[f'{variant}_fold_{f}'][wp] for f in FOLDS}
            out['variants'][variant][wp]['thresholds'] = {
                f: {'mel': t[f]['mel_threshold'], 'cancer': t[f]['cancer_threshold'],
                    'fp_limit': t[f]['fp_limit']} for f in FOLDS}
            for _, r in test.iterrows():
                signal_rows.append({'img_id': r['img_id'], 'lesion_key': r['lesion_key'],
                                    'diagnostic': r['diagnostic'], 'group': r['group'],
                                    'variant': variant, 'working_point': wp,
                                    'signal': bool(r['signal']),
                                    'mel4_signal': bool(r['mel4_signal']),
                                    'prev_signal': bool(r['prev_signal'])})

    pd.DataFrame(signal_rows).to_csv(os.path.join(run_dir, 'test_signals.csv'), index=False)

    with open(os.path.join(run_dir, 'recomputed_metrics.json'), 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=2, default=float)

    # печать таблиц
    print('\n=== ПО СНИМКАМ (тест, пороги фолдов) ===')
    print('%-12s %-10s %8s %10s %10s %10s' % ('вариант', 'точка', 'MEL', 'FP NEV/SEK', 'BCC', 'SCC'))
    for variant in VARIANTS:
        for wp, label in (('main', 'main 5.66%'), ('alt_10pct', 'alt 10%')):
            m = out['variants'][variant][wp]['by_image']
            print('%-12s %-10s %8s %10s %10s %10s' % (
                variant, label,
                f"{m['mel']['found']}/{m['mel']['total']}",
                f"{m['benign']['fp']}/{m['benign']['total']}",
                f"{m['bcc']['flagged']}/{m['bcc']['n']}",
                f"{m['scc']['flagged']}/{m['scc']['n']}"))
    m = out['variants']['multiclass']['main']['by_image']
    print('\nБаза по снимкам: MEL 4  %d/%d найдено, FP %d/%d, BCC %d/%d, SCC %d/%d' % (
        m['mel4']['mel']['found'], m['mel4']['mel']['total'], m['mel4']['benign']['fp'],
        m['mel4']['benign']['total'], m['mel4']['bcc']['flagged'], m['mel4']['bcc']['n'],
        m['mel4']['scc']['flagged'], m['mel4']['scc']['n']))
    print('База по снимкам: прежняя MobileNetV2  %d/%d найдено, FP %d/%d, BCC %d/%d, SCC %d/%d' % (
        m['prev']['mel']['found'], m['prev']['mel']['total'], m['prev']['benign']['fp'],
        m['prev']['benign']['total'], m['prev']['bcc']['flagged'], m['prev']['bcc']['n'],
        m['prev']['scc']['flagged'], m['prev']['scc']['n']))
    print('\nСохранено:', os.path.join(run_dir, 'recomputed_metrics.json'))


if __name__ == '__main__':
    main()
