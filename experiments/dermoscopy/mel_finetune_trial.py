# -*- coding: utf-8 -*-
"""
Пробный локальный прогон двух коротких дообучений HAM-модели.

Контроль: вес 1 (отрицат.), 2 (MEL/BCC/AKIEC).
Опыт:    вес 1 (отрицат.), 4 (MEL), 2 (BCC/AKIEC).

Обе ветки стартуют с одной сохранённой модели, новый оптимизатор, 3 эпохи,
seed 42, одинаковый порядок/предобработка/обучаемые слои. Веса передаются
третьим элементом tf.data (sample_weight) и проверяются на «ровно один раз».

Запуск:  venv\\Scripts\\python.exe experiments/dermoscopy/mel_finetune_trial.py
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
SPLIT_DIR = os.path.join(BASE, 'model', 'experiments', 'ham10000_grouped_v2')
IMAGES_DIR = os.path.join(BASE, 'data', 'images')
OUT_DIR = os.path.join(BASE, 'model', 'experiments', 'mel_reduce_misses', 'finetune_trial')

SEED = 42
IMG = (224, 224)
BATCH = 32
EPOCHS = 3
LR = 1e-5
SUBSET = 300

CONTROL_W = {'mel': 2.0, 'bcc': 2.0, 'akiec': 2.0, 'nv': 1.0, 'bkl': 1.0, 'df': 1.0, 'vasc': 1.0}
EXPERIMENT_W = {'mel': 4.0, 'bcc': 2.0, 'akiec': 2.0, 'nv': 1.0, 'bkl': 1.0, 'df': 1.0, 'vasc': 1.0}

os.makedirs(OUT_DIR, exist_ok=True)
tf.keras.utils.set_random_seed(SEED)
np.random.seed(SEED)


def build_model():
    base = keras.applications.MobileNetV2(input_shape=IMG + (3,),
                                          include_top=False, weights='imagenet')
    base.trainable = False
    inputs = keras.Input(shape=IMG + (3,), name='rgb')
    x = keras.layers.Rescaling(1 / 127.5, offset=-1)(inputs)
    x = base(x, training=False)
    x = keras.layers.GlobalAveragePooling2D()(x)
    x = keras.layers.Dropout(0.3)(x)
    x = keras.layers.Dense(256, activation='relu')(x)
    x = keras.layers.Dropout(0.3)(x)
    out = keras.layers.Dense(1, activation='sigmoid', name='positive_score')(x)
    return keras.Model(inputs, out, name='dermascreen_mobilenetv2'), base


def set_finetune_trainable(base):
    base.trainable = True
    for layer in base.layers[:-35]:
        layer.trainable = False
    for layer in base.layers:
        if isinstance(layer, keras.layers.BatchNormalization):
            layer.trainable = False


def make_dataset(part, weights_map, training=False, shuffle_seed=SEED):
    paths = part['path'].to_numpy(dtype=str)
    labels = part['label'].to_numpy(dtype=np.float32)
    weights = part['dx'].map(weights_map).to_numpy(dtype=np.float32)

    augment = keras.Sequential([
        keras.layers.RandomFlip('horizontal_and_vertical', seed=SEED),
        keras.layers.RandomRotation(0.08, seed=SEED + 1),
        keras.layers.RandomZoom((-0.12, 0.12), seed=SEED + 2),
        keras.layers.RandomTranslation(0.05, 0.05, seed=SEED + 3),
        keras.layers.RandomContrast(0.10, seed=SEED + 4),
    ])

    ds = tf.data.Dataset.from_tensor_slices((paths, labels, weights))
    if training:
        ds = ds.shuffle(len(part), seed=shuffle_seed, reshuffle_each_iteration=True)

    def decode(path, label, weight):
        rgb = tf.image.decode_jpeg(tf.io.read_file(path), channels=3)
        rgb = tf.image.resize(rgb, IMG, method='bilinear')
        return rgb, label, weight

    ds = ds.map(decode, num_parallel_calls=tf.data.AUTOTUNE).batch(BATCH)
    if training:
        ds = ds.map(lambda imgs, labs, wts: (augment(imgs, training=True), labs, wts))
    return ds.prefetch(tf.data.AUTOTUNE)


def verify_weights_once(model, ds):
    """Проверяет, что sample_weight применяется ровно один раз.

    При однократном применении loss(w) = sum(w_i * l_i) / n линеен по весу,
    поэтому L(2w) ~= 2 * L(w). При нулевом применении L(2w) == L(w),
    при двойном (w^2) L(2w) ~= 4 * L(w)."""
    images, labels, weights = next(iter(ds.take(1)))
    model.compile(optimizer='adam', loss='binary_crossentropy')
    l1 = float(model.evaluate(images, labels, sample_weight=weights, verbose=0))
    l2 = float(model.evaluate(images, labels, sample_weight=2 * weights, verbose=0))
    linear = abs(l2 - 2 * l1) < 1e-3 * max(1.0, abs(l1))
    print('  verify_weights_once: L(w)=%.6f L(2w)=%.6f (ожидалось ~%.6f) линейно=%s'
          % (l1, l2, 2 * l1, linear))
    return linear


def run_branch(model, base, name, weights_map, train_ds, val_ds):
    print('\n=== ветка %s ===' % name)
    set_finetune_trainable(base)
    model.compile(optimizer=keras.optimizers.Adam(LR), loss='binary_crossentropy',
                  metrics=[keras.metrics.AUC(name='auc')])
    hist = model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS, verbose=2)
    val_p = model.predict(val_ds, verbose=0).ravel()
    return val_p, hist.history


def threshold_at_limit(scores, dx_series, label_series, limit):
    scores = scores.astype(np.float64)
    is_neg = (label_series == 0).to_numpy()
    is_mel = (dx_series == 'mel').to_numpy()
    best_key = None
    best = None
    for t in np.unique(scores):
        fp = int(((scores >= t) & is_neg).sum())
        mel = int(((scores >= t) & is_mel).sum())
        if fp > limit:
            continue
        key = (mel, -fp, t)
        if best_key is None or key > best_key:
            best_key = key
            best = (t, fp, mel)
    t, fp, mel = best
    pos = scores >= t
    return {'threshold': float(t), 'fp': fp, 'mel_found': mel,
            'mel_missed': int(is_mel.sum()) - mel,
            'bcc_found': int(((scores >= t) & (dx_series == 'bcc').to_numpy()).sum()),
            'akiec_found': int(((scores >= t) & (dx_series == 'akiec').to_numpy()).sum())}


def main():
    print('Загрузка базовой модели...')
    model, base = build_model()
    loaded = keras.models.load_model(MODEL_PATH)
    model.set_weights(loaded.get_weights())
    print('Базовая модель загружена (веса HAM grouped v2).')

    train = pd.read_csv(os.path.join(SPLIT_DIR, 'train.csv'))
    val = pd.read_csv(os.path.join(SPLIT_DIR, 'val.csv'))
    train['path'] = train['image_id'].apply(lambda i: os.path.join(IMAGES_DIR, i + '.jpg'))
    val['path'] = val['image_id'].apply(lambda i: os.path.join(IMAGES_DIR, i + '.jpg'))

    # подмножество обучения (стратифицировано по dx)
    from sklearn.model_selection import train_test_split
    train_sub, _ = train_test_split(train, train_size=SUBSET, stratify=train['dx'],
                                    random_state=SEED)
    train_sub = train_sub.reset_index(drop=True)
    print('Подмножество train: %d снимков | dx: %s' %
          (len(train_sub), train_sub['dx'].value_counts().to_dict()))

    # базовые оценки на валидации (до дообучения)
    val_ds_eval = make_dataset(val, CONTROL_W, training=False)
    base_val_p = model.predict(val_ds_eval, verbose=0).ravel()

    # контрольная ветка
    ctrl_train_ds = make_dataset(train_sub, CONTROL_W, training=True)
    ctrl_val_ds = make_dataset(val, CONTROL_W, training=False)
    assert verify_weights_once(model, ctrl_train_ds), 'Вес применяется не ровно один раз'
    ctrl_val_p, ctrl_hist = run_branch(model, base, 'контроль (MEL=2)', CONTROL_W,
                                       ctrl_train_ds, ctrl_val_ds)

    # опытная ветка — снова с базовой модели
    model, base = build_model()
    loaded = keras.models.load_model(MODEL_PATH)
    model.set_weights(loaded.get_weights())
    exp_train_ds = make_dataset(train_sub, EXPERIMENT_W, training=True)
    exp_val_ds = make_dataset(val, EXPERIMENT_W, training=False)
    exp_val_p, exp_hist = run_branch(model, base, 'опыт (MEL=4)', EXPERIMENT_W,
                                     exp_train_ds, exp_val_ds)

    # сравнение при лимите 81
    print('\n' + '=' * 70)
    print('СРАВНЕНИЕ НА ВАЛИДАЦИИ ПРИ ЛИМИТЕ 81 FP (пробный прогон, %d train)' % SUBSET)
    print('=' * 70)
    result = {'subset_train': SUBSET, 'limit': 81}
    for name, p in [('base', base_val_p), ('control', ctrl_val_p), ('experiment', exp_val_p)]:
        row = threshold_at_limit(p, val['dx'], val['label'], 81)
        result[name] = row
        print('  %-10s порог=%.5f FP=%d MEL_найд=%d MEL_проп=%d BCC=%d AKIEC=%d' %
              (name, row['threshold'], row['fp'], row['mel_found'], row['mel_missed'],
               row['bcc_found'], row['akiec_found']))

    result['control_history'] = {k: [float(v) for v in vals] for k, vals in ctrl_hist.items()}
    result['experiment_history'] = {k: [float(v) for v in vals] for k, vals in exp_hist.items()}
    with open(os.path.join(OUT_DIR, 'trial_result.json'), 'w', encoding='utf-8') as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    # сохранить оценки
    pd.DataFrame({'image_id': val['image_id'], 'dx': val['dx'], 'label': val['label'],
                  'base': base_val_p, 'control': ctrl_val_p, 'experiment': exp_val_p}) \
        .to_csv(os.path.join(OUT_DIR, 'trial_val_scores.csv'), index=False)

    print('\nАртефакты в', OUT_DIR)


if __name__ == '__main__':
    main()
