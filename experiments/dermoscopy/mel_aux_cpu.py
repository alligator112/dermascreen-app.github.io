# -*- coding: utf-8 -*-
"""
Отдельный балл меланомы на CPU (часть 2 доводки).

- Фиксирует веса ветки MEL 4, проверяет разбиение ham10000_grouped_v2.
- Извлекает признаки global_average_pooling2d (инференс, батчи) с кешем.
- Обучает Pipeline(StandardScaler, LogisticRegression(C=1, class_weight=balanced,
  max_iter=1000)) на HAM train для отдельного балла MEL (mel=1, остальные=0).
- Сравнивает на HAM val три варианта и сохраняет артефакты в mel_aux_cpu/<run_id>/.

Запуск:  venv\\Scripts\\python.exe experiments/dermoscopy/mel_aux_cpu.py
"""

import os
import json
import hashlib
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
import joblib

BASE = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
MODEL_PATH = os.path.join(BASE, 'model', 'experiments', 'mel_reduce_misses',
                          '20261127T045257Z', 'skin_model_experiment.keras')
SPLIT_DIR = os.path.join(BASE, 'model', 'experiments', 'ham10000_grouped_v2')
IMAGES_DIR = os.path.join(BASE, 'data', 'images')
RUN_ID = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
OUT_DIR = os.path.join(BASE, 'model', 'experiments', 'mel_aux_cpu', RUN_ID)
CACHE = os.path.join(BASE, 'model', 'experiments', 'mel_aux_cpu', 'feature_cache.npz')

IMG = (224, 224)
BATCH = 32
FIXED_THRESHOLD = 0.6230511665344238
HIGH_CODES = {'mel', 'bcc', 'akiec'}
EXPECTED_SHA = {
    'train': 'ee54ff81dce59fd1fb6d8b485362df64499ab4bbb511704c67429b2432b813c6',
    'val': 'b59d2734087efd1d303fe5dcf9f03fc7582579d1f3eef75aa75172d65d852160',
    'test': '7af9f13d5b87cb48370abb440972cf944847a1960fed16946a6139270ce29d1a',
}
FP_LIMIT = 79
BCC_AKIEC_MIN = 70


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def verify_split():
    parts = {}
    for name in ('train', 'val', 'test'):
        p = os.path.join(SPLIT_DIR, name + '.csv')
        got = sha256_file(p)
        assert got == EXPECTED_SHA[name], f'SHA {name}.csv'
        parts[name] = pd.read_csv(p)
    for col in ('image_id', 'lesion_id', 'group_id'):
        sets = [set(p[col]) for p in parts.values()]
        for i in range(3):
            for j in range(i + 1, 3):
                assert not (sets[i] & sets[j]), f'Пересечение {col}'
        assert len(set().union(*sets)) == sum(len(s) for s in sets), f'Дубли {col}'
    print('Разбиение проверено: суммы и отсутствие пересечений OK.')
    return parts


def make_ds(part):
    paths = part['path'].to_numpy(dtype=str)

    def decode(path):
        rgb = tf.image.decode_jpeg(tf.io.read_file(path), channels=3)
        rgb = tf.image.resize(rgb, IMG, method='bilinear')
        return rgb

    ds = tf.data.Dataset.from_tensor_slices(paths)
    ds = ds.map(decode, num_parallel_calls=tf.data.AUTOTUNE).batch(BATCH)
    return ds.prefetch(tf.data.AUTOTUNE)


def extract_features(parts):
    """Возвращает {name: (image_ids, gap_features, nn_scores)} с кешем."""
    model = keras.models.load_model(MODEL_PATH)
    gap_layer = next(l for l in model.layers
                     if isinstance(l, keras.layers.GlobalAveragePooling2D))
    combined = keras.Model(inputs=model.input, outputs=[gap_layer.output, model.output])

    if os.path.exists(CACHE):
        z = np.load(CACHE, allow_pickle=True)
        print('Кеш признаков найден:', CACHE)
        out = {}
        for name in ('train', 'val', 'test'):
            mask = z['split'] == name
            out[name] = (z['image_id'][mask], z['gap'][mask], z['nn'][mask])
        return out

    out = {}
    for name in ('train', 'val', 'test'):
        part = parts[name]
        ids = part['image_id'].to_numpy()
        gap, nn = combined.predict(make_ds(part), verbose=0)
        out[name] = (ids, gap.astype(np.float32), nn.ravel().astype(np.float32))
        print(name, 'признаки:', gap.shape)

    os.makedirs(os.path.dirname(CACHE), exist_ok=True)
    np.savez(CACHE,
             image_id=np.concatenate([out[n][0] for n in ('train', 'val', 'test')]),
             split=np.concatenate([[n] * len(out[n][0]) for n in ('train', 'val', 'test')]),
             gap=np.concatenate([out[n][1] for n in ('train', 'val', 'test')]),
             nn=np.concatenate([out[n][2] for n in ('train', 'val', 'test')]))
    cache_meta = {
        'model_sha256': sha256_file(MODEL_PATH),
        'split_sha256': dict(EXPECTED_SHA),
        'preprocess': 'rgb 224x224 bilinear, 0-255, normalization in model',
        'layer': 'global_average_pooling2d',
    }
    with open(CACHE + '.json', 'w', encoding='utf-8') as f:
        json.dump(cache_meta, f, ensure_ascii=False, indent=2)
    return out


def test_or_logic():
    """Маленький пример: равные баллы и снимок, отмеченный обоими баллами."""
    nn = np.array([0.9, 0.8, 0.8, 0.3, 0.2, 0.1])
    mel = np.array([0.7, 0.1, 0.1, 0.7, 0.5, 0.1])
    dx = np.array(['mel', 'neg', 'neg', 'mel', 'neg', 'neg'])
    is_mel = dx == 'mel'
    is_neg = ~is_mel

    def stats(tg, tm):
        fired = (nn >= tg) | (mel >= tm)
        return int((fired & is_mel).sum()), int((fired & is_neg).sum())

    # 1. равные баллы: два neg с nn=0.8 обрабатываются вместе (оба >= 0.8)
    assert stats(0.8, np.inf) == (1, 2), stats(0.8, np.inf)
    # 2. двойное срабатывание: idx0 (nn=0.9>=0.8 И mel=0.7>=0.7) считается один раз;
    #    idx3 (mel=0.7) добавляется баллом MEL -> MEL=2, neg=2
    assert stats(0.8, 0.7) == (2, 2), stats(0.8, 0.7)
    print('test_or_logic OK: равные баллы и двойное срабатывание учтены верно.')


def main():
    test_or_logic()
    parts = verify_split()
    for name in parts:
        parts[name]['path'] = parts[name]['image_id'].apply(
            lambda i: os.path.join(IMAGES_DIR, i + '.jpg'))

    feats = extract_features(parts)

    # --- обучение логистической регрессии MEL ---
    ids_tr, gap_tr, _ = feats['train']
    train = parts['train'].set_index('image_id').loc[ids_tr]
    y_mel = (train['dx'] == 'mel').astype(int).to_numpy()
    clf = Pipeline([('scaler', StandardScaler()),
                    ('clf', LogisticRegression(C=1, class_weight='balanced', max_iter=1000))])
    clf.fit(gap_tr, y_mel)
    print('Логистическая регрессия MEL обучена на %d снимках.' % len(gap_tr))

    # --- оценки на валидации ---
    ids_va, gap_va, nn_va = feats['val']
    val = parts['val'].set_index('image_id').loc[ids_va]
    mel_va = clf.predict_proba(gap_va)[:, 1]

    is_mel = (val['dx'] == 'mel').to_numpy()
    is_neg = (val['label'] == 0).to_numpy()
    is_bcc = (val['dx'] == 'bcc').to_numpy()
    is_akiec = (val['dx'] == 'akiec').to_numpy()

    def full_stats(m):
        return {
            'mel_found': int((m & is_mel).sum()),
            'mel_missed': int(is_mel.sum()) - int((m & is_mel).sum()),
            'fp': int((m & is_neg).sum()),
            'bcc_found': int((m & is_bcc).sum()),
            'akiec_found': int((m & is_akiec).sum()),
            'bcc_akiec': int((m & (is_bcc | is_akiec)).sum()),
        }

    def select(candidates, require_bcc_akiec=True):
        """candidates: список (key, mask). Возвращает (key, mask) или None.
        Порядок: max MEL, min FP, max BCC+AKIEC, затем выше key."""
        best = None  # (sort_key, key, mask)
        for key, m in candidates:
            mel = int((m & is_mel).sum())
            fp = int((m & is_neg).sum())
            bccak = int((m & (is_bcc | is_akiec)).sum())
            if fp > FP_LIMIT:
                continue
            if require_bcc_akiec and bccak < BCC_AKIEC_MIN:
                continue
            sort_key = (mel, -fp, bccak, key)
            if best is None or sort_key > best[0]:
                best = (sort_key, key, m)
        if best is None:
            return None
        return best[1], best[2]

    # --- вариант 1: общий балл + фиксированный порог ветки MEL 4 ---
    v1_mask = nn_va >= FIXED_THRESHOLD
    v1 = full_stats(v1_mask)

    # --- вариант 2: лучший одиночный порог общего балла ---
    v2_key, v2_mask = select([(t, nn_va >= t) for t in np.unique(nn_va)])
    v2 = full_stats(v2_mask)

    # --- вариант 3: общий балл >= t_group ИЛИ балл MEL >= t_mel ---
    candidates = []
    for B in (45, 55, 65, 75):
        tg_cands = [(t, int(((nn_va >= t) & is_neg).sum())) for t in np.unique(nn_va)]
        tg_cands = [(t, fp) for t, fp in tg_cands if fp <= B]
        if not tg_cands:
            continue
        t_group = max(tg_cands, key=lambda x: (x[1], x[0]))[0]
        for t_mel in list(np.unique(mel_va)) + [np.inf]:
            candidates.append(((t_group, t_mel), (nn_va >= t_group) | (mel_va >= t_mel)))

    v3_pick = select(candidates, require_bcc_akiec=True)
    v3_relaxed_pick = select(candidates, require_bcc_akiec=False)
    v3_valid = v3_pick is not None
    v3_key = v3_pick[0] if v3_valid else v3_relaxed_pick[0]
    v3_mask = v3_pick[1] if v3_valid else v3_relaxed_pick[1]
    v3 = full_stats(v3_mask)
    v3_relaxed = full_stats(v3_relaxed_pick[1])

    # --- снимки, которые вариант 3 дополнительно нашёл/потерял относительно v2 ---
    val_ids = val.index.to_numpy()
    gained = val_ids[v3_mask & ~v2_mask]
    lost = val_ids[v2_mask & ~v3_mask]
    gained_mel = val_ids[v3_mask & ~v2_mask & is_mel]
    lost_mel = val_ids[v2_mask & ~v3_mask & is_mel]

    passed = (v3_valid and
              v3['mel_found'] - v2['mel_found'] >= 5 and
              v3['fp'] <= FP_LIMIT and
              v3['bcc_akiec'] >= BCC_AKIEC_MIN)

    summary = {
        'run_id': RUN_ID,
        'model_sha256': sha256_file(MODEL_PATH),
        'feature_cache': os.path.relpath(CACHE, BASE),
        'threshold_fixed': FIXED_THRESHOLD,
        'limits': {'fp': FP_LIMIT, 'bcc_akiec_min': BCC_AKIEC_MIN},
        'variants': {
            'v1_fixed_threshold': {'threshold': FIXED_THRESHOLD, **v1},
            'v2_best_single_threshold': {'threshold': float(v2_key), **v2},
            'v3_or_rule_valid': bool(v3_valid),
            'v3_or_rule': {'t_group': float(v3_key[0]),
                           't_mel': None if np.isinf(v3_key[1]) else float(v3_key[1]),
                           **v3},
            'v3_or_rule_relaxed_bcc_akiec': {
                't_group': float(v3_relaxed_pick[0][0]),
                't_mel': None if np.isinf(v3_relaxed_pick[0][1]) else float(v3_relaxed_pick[0][1]),
                **v3_relaxed},
        },
        'v3_vs_v2': {
            'mel_gained': int(len(gained_mel)), 'mel_lost': int(len(lost_mel)),
            'additional_found_image_ids': [str(i) for i in gained],
            'lost_image_ids': [str(i) for i in lost],
        },
        'candidate_passed': bool(passed),
        'tie_resolution_order': 'max MEL -> min FP -> max BCC+AKIEC -> выше порог/(t_group,t_mel)',
        'libraries': {'tensorflow': tf.__version__, 'keras': keras.__version__,
                      'sklearn': __import__('sklearn').__version__},
        'val_totals': {'mel': int(is_mel.sum()), 'neg': int(is_neg.sum()),
                       'bcc': int(is_bcc.sum()), 'akiec': int(is_akiec.sum())},
    }
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(os.path.join(OUT_DIR, 'summary.json'), 'w', encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    joblib.dump(clf, os.path.join(OUT_DIR, 'mel_classifier.joblib'))
    pd.DataFrame({'image_id': ids_va, 'dx': val['dx'].to_numpy(),
                  'label': val['label'].to_numpy(),
                  'nn_score': nn_va, 'mel_score': mel_va}).to_csv(
        os.path.join(OUT_DIR, 'val_scores.csv'), index=False)

    # --- вывод ---
    print('\n' + '=' * 72)
    print('СРАВНЕНИЕ НА HAM val (MEL=%d, отриц=%d, BCC=%d, AKIEC=%d)' %
          (summary['val_totals']['mel'], summary['val_totals']['neg'],
           summary['val_totals']['bcc'], summary['val_totals']['akiec']))
    print('=' * 72)
    print('  v1 фикс. порог %.5f:  MEL=%d/%d FP=%d BCC=%d AKIEC=%d (BCC+AK=%d)' %
          (FIXED_THRESHOLD, v1['mel_found'], v1['mel_missed'] + v1['mel_found'],
           v1['fp'], v1['bcc_found'], v1['akiec_found'], v1['bcc_akiec']))
    print('  v2 лучший порог %.5f: MEL=%d/%d FP=%d BCC=%d AKIEC=%d (BCC+AK=%d)' %
          (v2_key, v2['mel_found'], v2['mel_missed'] + v2['mel_found'],
           v2['fp'], v2['bcc_found'], v2['akiec_found'], v2['bcc_akiec']))
    v3_label = 'v3 OR (допустим)' if v3_valid else 'v3 OR (НЕ допустим)'
    print('  %s (t_group=%.5f, t_mel=%s): MEL=%d/%d FP=%d BCC=%d AKIEC=%d (BCC+AK=%d)' %
          (v3_label, v3_key[0], 'inf' if np.isinf(v3_key[1]) else '%.5f' % v3_key[1],
           v3['mel_found'], v3['mel_missed'] + v3['mel_found'],
           v3['fp'], v3['bcc_found'], v3['akiec_found'], v3['bcc_akiec']))
    if not v3_valid:
        print('  (relax: без ограничения BCC+AK — MEL=%d/%d FP=%d BCC+AK=%d)' %
              (v3_relaxed['mel_found'], v3_relaxed['mel_missed'] + v3_relaxed['mel_found'],
               v3_relaxed['fp'], v3_relaxed['bcc_akiec']))
    print()
    print('v3 vs v2: дополнительно найдено MEL %d, потеряно MEL %d' %
          (len(gained_mel), len(lost_mel)))
    print('Кандидат прошёл условия:', passed)
    if not passed:
        unmet = []
        if not v3_valid:
            unmet.append('нет допустимого OR-варианта: BCC+AK < %d при всех бюджетах t_group 45/55/65/75' % BCC_AKIEC_MIN)
        if v3['mel_found'] - v2['mel_found'] < 5:
            unmet.append('MEL меньше на %d (нужно >=5)' % (v3['mel_found'] - v2['mel_found']))
        if v3['fp'] > FP_LIMIT:
            unmet.append('FP=%d > %d' % (v3['fp'], FP_LIMIT))
        if v3['bcc_akiec'] < BCC_AKIEC_MIN:
            unmet.append('BCC+AK=%d < %d' % (v3['bcc_akiec'], BCC_AKIEC_MIN))
        print('Не выполнено:', '; '.join(unmet))
    print('Артефакты:', OUT_DIR)


if __name__ == '__main__':
    main()
