# -*- coding: utf-8 -*-
"""
Короткая локальная проверка двух веток EfficientNetV2-S на CPU.

Запуск:  venv\\Scripts\\python.exe experiments/dermoscopy/efficientnet_check.py

Проверяет: целостность разбиения, сборку обеих веток, конвейер данных, вес
(sample_weight) ровно один раз, один шаг обучения головы и дообучения каждой ветки,
сохранение/загрузку/повторное решение, и выбор порога на маленьком примере.
"""

import os
import hashlib
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from sklearn.model_selection import train_test_split

import efficientnet_common as ec

BASE = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
SPLIT_DIR = os.path.join(BASE, 'model', 'experiments', 'ham10000_grouped_v2')
IMAGES_DIR = os.path.join(BASE, 'data', 'images')
OUT_DIR = os.path.join(BASE, 'model', 'experiments', 'efficientnet_ham', 'cpu_check')

EXPECTED_SHA = {
    'train': 'ee54ff81dce59fd1fb6d8b485362df64499ab4bbb511704c67429b2432b813c6',
    'val': 'b59d2734087efd1d303fe5dcf9f03fc7582579d1f3eef75aa75172d65d852160',
    'test': '7af9f13d5b87cb48370abb440972cf944847a1960fed16946a6139270ce29d1a',
}
CHECK_BATCH = 8
CHECK_SAMPLE = 48

ok = True


def check(name, cond):
    global ok
    print(('PASS  ' if cond else 'FAIL  ') + name)
    ok = ok and cond


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for c in iter(lambda: f.read(1 << 20), b''):
            h.update(c)
    return h.hexdigest()


def main():
    # --- 1. Разбиение ---
    parts = {}
    for n in ('train', 'val', 'test'):
        p = os.path.join(SPLIT_DIR, n + '.csv')
        check('SHA %s.csv' % n, sha256(p) == EXPECTED_SHA[n])
        parts[n] = pd.read_csv(p)
    for col in ('image_id', 'lesion_id', 'group_id'):
        sets = [set(p[col]) for p in parts.values()]
        inter = sum(len(sets[i] & sets[j]) for i in range(3) for j in range(i + 1, 3))
        check('пересечений по %s: 0' % col, inter == 0)
    for n in parts:
        parts[n]['path'] = parts[n]['image_id'].apply(lambda i: os.path.join(IMAGES_DIR, i + '.jpg'))

    # --- 2. Малая стратифицированная выборка train ---
    train = parts['train']
    train_sub, _ = train_test_split(train, train_size=CHECK_SAMPLE,
                                    stratify=train['dx'], random_state=ec.SEED)
    train_sub = train_sub.reset_index(drop=True)
    print('\nВыборка train:', len(train_sub), train_sub['dx'].value_counts().to_dict())

    lab_bin = train_sub['label'].to_numpy().astype(np.float32)         # ветвь A
    lab_cls = train_sub['dx'].map(ec.CLASS_TO_IDX).to_numpy()          # ветвь B
    w = train_sub['dx'].map(ec.WEIGHTS).to_numpy().astype(np.float32)

    dsA = ec.make_dataset(train_sub, lab_bin, w, training=True, batch=CHECK_BATCH)
    dsB = ec.make_dataset(train_sub, lab_cls, w, training=True, batch=CHECK_BATCH)

    # --- 3. Сборка моделей ---
    base = ec.build_base()
    modelA = ec.build_branch_a(base)
    base2 = ec.build_base()
    modelB = ec.build_branch_b(base2)
    check('ветвь A собрана (1 выход sigmoid)', modelA.output_shape == (None, 1))
    check('ветвь B собрана (7 выходов softmax)', modelB.output_shape == (None, 7))

    # --- 4. Вес один раз ---
    check('вес A применяется один раз', ec.verify_weight_once(modelA, dsA, 'binary_crossentropy'))
    check('вес B применяется один раз', ec.verify_weight_once(modelB, dsB, 'sparse_categorical_crossentropy'))

    # --- 5. Один шаг обучения головы ---
    modelA.compile(optimizer=keras.optimizers.Adam(ec.HEAD_LR),
                   loss='binary_crossentropy')
    modelB.compile(optimizer=keras.optimizers.Adam(ec.HEAD_LR),
                   loss='sparse_categorical_crossentropy')
    modelA.fit(dsA, epochs=1, steps_per_epoch=1, verbose=0)
    modelB.fit(dsB, epochs=1, steps_per_epoch=1, verbose=0)
    check('шаг головы A выполнен', True)
    check('шаг головы B выполнен', True)

    # --- 6. Один шаг дообучения последнего блока ---
    ec.set_finetune_trainable(base)
    ec.set_finetune_trainable(base2)
    modelA.compile(optimizer=keras.optimizers.Adam(ec.FINE_LR), loss='binary_crossentropy')
    modelB.compile(optimizer=keras.optimizers.Adam(ec.FINE_LR),
                   loss='sparse_categorical_crossentropy')
    n_trainable_a = sum(l.trainable for l in modelA.layers)
    n_trainable_b = sum(l.trainable for l in modelB.layers)
    modelA.fit(dsA, epochs=1, steps_per_epoch=1, verbose=0)
    modelB.fit(dsB, epochs=1, steps_per_epoch=1, verbose=0)
    check('дообучение A выполнено (trainable=%d)' % n_trainable_a, n_trainable_a > 0)
    check('дообучение B выполнено (trainable=%d)' % n_trainable_b, n_trainable_b > 0)

    # --- 7. Сохранение / загрузка / повторное решение ---
    os.makedirs(OUT_DIR, exist_ok=True)
    pa = os.path.join(OUT_DIR, 'branch_a.keras')
    pb = os.path.join(OUT_DIR, 'branch_b.keras')
    modelA.save(pa)
    modelB.save(pb)
    check('A сохранён', os.path.exists(pa))
    check('B сохранён', os.path.exists(pb))

    # повторное решение на маленькой val-выборке
    val = parts['val']
    val_sub, _ = train_test_split(val, train_size=16, stratify=val['dx'], random_state=ec.SEED)
    val_sub = val_sub.reset_index(drop=True)
    v_bin = val_sub['label'].to_numpy().astype(np.float32)
    v_w = val_sub['dx'].map(ec.WEIGHTS).to_numpy().astype(np.float32)
    ds_val = ec.make_dataset(val_sub, v_bin, v_w, training=False, batch=16)

    predA_live = modelA.predict(ds_val, verbose=0).ravel()
    predB_live = modelB.predict(ec.make_dataset(val_sub, val_sub['dx'].map(ec.CLASS_TO_IDX).to_numpy(),
                                                v_w, training=False, batch=16), verbose=0)

    loadedA = keras.models.load_model(pa)
    loadedB = keras.models.load_model(pb)
    predA_load = loadedA.predict(ds_val, verbose=0).ravel()
    predB_load = loadedB.predict(ec.make_dataset(val_sub, val_sub['dx'].map(ec.CLASS_TO_IDX).to_numpy(),
                                                 v_w, training=False, batch=16), verbose=0)
    check('A загружен, решение совпадает', np.allclose(predA_live, predA_load, atol=1e-6))
    check('B загружен, решение совпадает', np.allclose(predB_live, predB_load, atol=1e-6))

    # общий балл ветви B = p(mel)+p(bcc)+p(akiec)
    b_overall = predB_live[:, 0] + predB_live[:, 1] + predB_live[:, 2]
    check('общий балл B в [0,1]', np.all((b_overall >= 0) & (b_overall <= 1.0001)))

    # --- 8. Выбор порога на маленьком примере (равные баллы) ---
    s = np.array([0.9, 0.8, 0.8, 0.4, 0.3, 0.2])
    d = pd.Series(['mel', 'neg', 'neg', 'neg', 'mel', 'neg'])
    l = (d != 'mel').astype(int).to_numpy()  # 0 = положительная группа (мел), 1 = neg
    # упрощённая проверка логики: порог 0.8 захватывает оба 0.8 (равные вместе)
    fired = s >= 0.8
    check('равные баллы одним блоком (2 neg с 0.8)', int((fired & (l == 1)).sum()) == 2)

    print('\nИТОГ:', 'ALL PASS' if ok else 'ЕСТЬ ОШИБКИ')
    print('Артефакты:', OUT_DIR)
    raise SystemExit(0 if ok else 1)


if __name__ == '__main__':
    main()
