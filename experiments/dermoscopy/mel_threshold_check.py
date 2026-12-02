# -*- coding: utf-8 -*-
"""
Проверка порогов текущей HAM-модели на валидации grouped v2 (1209 снимков).

Запуск:  venv\\Scripts\\python.exe experiments/dermoscopy/mel_threshold_check.py

- Грузит model/experiments/ham10000_grouped_v2/20261126T144100Z/skin_model.keras.
- Прогоняет модель на val.csv с предобработкой из DermaScreen_Grouped_Colab.ipynb:
  decode_jpeg + resize 224x224 bilinear, вход [0,255] (Rescaling внутри модели).
- Считает таблицу порогов: старый порог и пороги с лимитом ложных сигналов 81/90/98.
- Критерий выбора: максимум найденных MEL; при равенстве — меньше ложных, затем выше порог.
- Проверяет случай одинаковых оценок на границе.
"""

import os
import json
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras

BASE = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
RUN_DIR = os.path.join(BASE, 'model', 'experiments', 'ham10000_grouped_v2', '20261126T144100Z')
MODEL_PATH = os.path.join(RUN_DIR, 'skin_model.keras')
VAL_CSV = os.path.join(BASE, 'model', 'experiments', 'ham10000_grouped_v2', 'val.csv')
IMAGES_DIR = os.path.join(BASE, 'data', 'images')
OUT_DIR = os.path.join(BASE, 'model', 'experiments', 'mel_reduce_misses', 'threshold_check')

IMG_SIZE = (224, 224)
BATCH = 32
OLD_THRESHOLD = 0.5216524600982666
LIMITS = [81, 90, 98]

os.makedirs(OUT_DIR, exist_ok=True)

print('Загрузка модели...')
model = keras.models.load_model(MODEL_PATH)
print('Модель загружена.')

val = pd.read_csv(VAL_CSV)
val['path'] = val['image_id'].apply(lambda i: os.path.join(IMAGES_DIR, i + '.jpg'))
print('val: %d снимков | dx: %s' % (len(val), val['dx'].value_counts().to_dict()))


def make_val_ds():
    paths = val['path'].to_numpy(dtype=str)

    def decode(path):
        rgb = tf.image.decode_jpeg(tf.io.read_file(path), channels=3)
        rgb = tf.image.resize(rgb, IMG_SIZE, method='bilinear')
        return rgb

    ds = tf.data.Dataset.from_tensor_slices(paths)
    ds = ds.map(decode, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.batch(BATCH)
    return ds.prefetch(tf.data.AUTOTUNE)


print('Прогон модели по валидации...')
val['score'] = model.predict(make_val_ds(), verbose=0).ravel().astype(np.float64)

# сохранить оценки
val[['image_id', 'lesion_id', 'dx', 'label', 'score']].to_csv(
    os.path.join(OUT_DIR, 'val_scores.csv'), index=False)

scores = val['score'].to_numpy()
is_neg = (val['label'] == 0).to_numpy()
is_mel = (val['dx'] == 'mel').to_numpy()
is_bcc = (val['dx'] == 'bcc').to_numpy()
is_akiec = (val['dx'] == 'akiec').to_numpy()

N_MEL = int(is_mel.sum())
N_NEG = int(is_neg.sum())


def evaluate(t):
    pos = scores >= t
    return {
        'threshold': float(t),
        'fp': int((pos & is_neg).sum()),
        'mel_found': int((pos & is_mel).sum()),
        'bcc_found': int((pos & is_bcc).sum()),
        'akiec_found': int((pos & is_akiec).sum()),
        'mel_missed': int((~pos & is_mel).sum()),
    }


def boundary_ties(t):
    """Сколько снимков с оценкой ровно на пороге и их разбивка по dx."""
    at = val[val['score'] == t]
    return {'count': len(at), 'by_dx': at['dx'].value_counts().to_dict(),
            'image_ids': at['image_id'].tolist()}


results = {'n_val': int(len(val)), 'n_mel': N_MEL, 'n_neg': N_NEG,
           'n_bcc': int(is_bcc.sum()), 'n_akiec': int(is_akiec.sum()),
           'old_threshold': OLD_THRESHOLD}

# старый порог
old = evaluate(OLD_THRESHOLD)
old['boundary_ties'] = boundary_ties(OLD_THRESHOLD)
results['old_threshold_row'] = old

# пороги по лимитам
limit_rows = []
for L in LIMITS:
    best_key = None
    best = None
    for t in np.unique(scores):
        fp = int(((scores >= t) & is_neg).sum())
        mel = int(((scores >= t) & is_mel).sum())
        if fp > L:
            continue
        key = (mel, -fp, t)  # max mel, min fp, max threshold
        if best_key is None or key > best_key:
            best_key = key
            best = (t, fp, mel)
    t, fp, mel = best
    row = evaluate(t)
    row['limit'] = L
    row['boundary_ties'] = boundary_ties(t)
    limit_rows.append(row)

results['limits'] = limit_rows

with open(os.path.join(OUT_DIR, 'threshold_table.json'), 'w', encoding='utf-8') as f:
    json.dump(results, f, ensure_ascii=False, indent=2)

# --- вывод ---
print()
print('=' * 78)
print('ТАБЛИЦА ПОРОГОВ (валидация, %d MEL, %d отрицательных)' % (N_MEL, N_NEG))
print('=' * 78)
hdr = ('%10s | %8s | %6s | %6s | %6s | %6s | %6s' %
       ('порог', 'FP', 'MEL_найд', 'MEL_проп', 'BCC', 'AKIEC', 'BCC+AK'))
print(hdr)
print('-' * 78)


def fmt(row, label):
    return ('%10s | %8d | %6d | %6d | %6d | %6d | %6d' %
            (label, row['fp'], row['mel_found'], row['mel_missed'],
             row['bcc_found'], row['akiec_found'],
             row['bcc_found'] + row['akiec_found']))


print(fmt(old, 'старый'))
for row in limit_rows:
    print(fmt(row, 'L%d' % row['limit']))
print('-' * 78)
print('Всего MEL=%d, BCC=%d, AKIEC=%d, отриц=%d' %
      (N_MEL, int(is_bcc.sum()), int(is_akiec.sum()), N_NEG))

print()
print('Случаи одинаковых оценок на границе:')
for name, row in [('старый', old)] + [('L%d' % r['limit'], r) for r in limit_rows]:
    bt = row['boundary_ties']
    print('  %s: порог %.6f, снимков с той же оценкой %d %s' %
          (name, row['threshold'], bt['count'], bt['by_dx']))

print()
print('Результаты сохранены в', OUT_DIR)
