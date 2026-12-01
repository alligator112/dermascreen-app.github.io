# -*- coding: utf-8 -*-
"""
Общие определения для эксперимента EfficientNetV2-S (две ветки).

Ветвь A — один общий бинарный выход (положительная группа mel+bcc+akiec).
Ветвь B — семь диагнозов softmax; общий балл = p(mel)+p(bcc)+p(akiec).

Вход обеих веток: RGB 300×300, float32 0–255 (нормализация встроена через
include_preprocessing=True). Одинаковые веса основы, аугментация, порядок данных,
оптимизатор, этапы и веса снимков (MEL=4, BCC=2, AKIEC=2, прочие=1).
"""

import os
import numpy as np
import tensorflow as tf
from tensorflow import keras

SEED = 42
SEED2 = 2026            # второй seed для повторного прогона
IMG = (300, 300)
BATCH = 32
HEAD_EPOCHS = 3
HEAD_LR = 1e-3
FINE_EPOCHS = 8
FINE_LR = 1e-5

CLASSES = ['mel', 'bcc', 'akiec', 'nv', 'bkl', 'df', 'vasc']
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}
HIGH_CODES = {'mel', 'bcc', 'akiec'}
WEIGHTS = {'mel': 4.0, 'bcc': 2.0, 'akiec': 2.0, 'nv': 1.0, 'bkl': 1.0, 'df': 1.0, 'vasc': 1.0}

FP_LIMIT = 79
BCC_AKIEC_MIN = 70


def build_base():
    return keras.applications.EfficientNetV2S(
        weights='imagenet', include_top=False, include_preprocessing=True,
        input_shape=IMG + (3,))


def build_branch_a(base, augment_in_model=False):
    base.trainable = False
    inputs = keras.Input(shape=IMG + (3,), name='rgb')
    images = augmenter()(inputs) if augment_in_model else inputs
    x = base(images, training=False)          # BatchNorm в инференсе
    x = keras.layers.GlobalAveragePooling2D()(x)
    x = keras.layers.Dropout(0.3)(x)
    x = keras.layers.Dense(256, activation='relu')(x)
    x = keras.layers.Dropout(0.3)(x)
    out = keras.layers.Dense(1, activation='sigmoid', dtype='float32', name='positive_score')(x)
    return keras.Model(inputs, out, name='dermascreen_effnet_binary')


def build_branch_b(base, augment_in_model=False):
    base.trainable = False
    inputs = keras.Input(shape=IMG + (3,), name='rgb')
    images = augmenter()(inputs) if augment_in_model else inputs
    x = base(images, training=False)
    x = keras.layers.GlobalAveragePooling2D()(x)
    x = keras.layers.Dropout(0.3)(x)
    x = keras.layers.Dense(256, activation='relu')(x)
    x = keras.layers.Dropout(0.3)(x)
    out = keras.layers.Dense(7, activation='softmax', dtype='float32', name='class_scores')(x)
    return keras.Model(inputs, out, name='dermascreen_effnet_multiclass')


def set_finetune_trainable(base):
    """Размораживаем последний блок (block6o) и top, кроме BatchNormalization."""
    base.trainable = True
    for layer in base.layers:
        layer.trainable = False
    for layer in base.layers:
        if (layer.name.startswith('block6o') or layer.name.startswith('top_')) and \
                not isinstance(layer, keras.layers.BatchNormalization):
            layer.trainable = True


def augmenter(seed=SEED):
    return keras.Sequential([
        keras.layers.RandomFlip('horizontal_and_vertical', seed=seed),
        keras.layers.RandomRotation(0.08, seed=seed + 1),
        keras.layers.RandomZoom((-0.12, 0.12), seed=seed + 2),
        keras.layers.RandomTranslation(0.05, 0.05, seed=seed + 3),
        keras.layers.RandomContrast(0.10, seed=seed + 4),
    ])


def make_dataset(part, labels, weights, training=False, seed=SEED, batch=BATCH,
                 augment_images=True):
    """part: DataFrame с 'path'; labels/weights: numpy. Возвращает tf.data.
    Третий элемент батча — вес (sample_weight)."""
    paths = part['path'].to_numpy(dtype=str)
    labels = labels.astype(np.float32)
    weights = weights.astype(np.float32)

    ds = tf.data.Dataset.from_tensor_slices((paths, labels, weights))
    if training:
        ds = ds.shuffle(len(part), seed=seed, reshuffle_each_iteration=True)

    def decode(path, label, weight):
        rgb = tf.image.decode_jpeg(tf.io.read_file(path), channels=3)
        rgb = tf.image.resize(rgb, IMG, method='bilinear')
        return rgb, label, weight

    ds = ds.map(decode, num_parallel_calls=tf.data.AUTOTUNE).batch(batch)
    if training and augment_images:
        aug = augmenter(seed)
        ds = ds.map(lambda imgs, labs, wts: (aug(imgs, training=True), labs, wts))
    return ds.prefetch(tf.data.AUTOTUNE)


def verify_weight_once(model, ds, loss='binary_crossentropy'):
    """Проверяет, что sample_weight применяется ровно один раз (линейность)."""
    images, labels, weights = next(iter(ds.take(1)))
    model.compile(optimizer='adam', loss=loss)
    l1 = float(model.evaluate(images, labels, sample_weight=weights, verbose=0))
    l2 = float(model.evaluate(images, labels, sample_weight=2 * weights, verbose=0))
    return abs(l2 - 2 * l1) < 1e-3 * max(1.0, abs(l1))


def select_threshold(scores, dx, label, fp_limit=FP_LIMIT, bcc_akiec_min=BCC_AKIEC_MIN):
    """Возвращает (порог, mel, fp, bccak) или None. score >= threshold.
    Порядок: max MEL, min FP, max BCC+AKIEC, max порог. Равные оценки одним блоком."""
    scores = scores.astype(np.float64)
    is_neg = (label == 0).to_numpy()
    is_mel = (dx == 'mel').to_numpy()
    is_bcc = (dx == 'bcc').to_numpy()
    is_akiec = (dx == 'akiec').to_numpy()
    best = None
    for t in np.unique(scores):
        m = scores >= t
        fp = int((m & is_neg).sum())
        mel = int((m & is_mel).sum())
        bccak = int((m & (is_bcc | is_akiec)).sum())
        if fp > fp_limit or bccak < bcc_akiec_min:
            continue
        key = (mel, -fp, bccak, t)
        if best is None or key > best[0]:
            best = (key, t, mel, fp, bccak)
    if best is None:
        return None
    return best[1], best[2], best[3], best[4]
