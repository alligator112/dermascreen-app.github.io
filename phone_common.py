# -*- coding: utf-8 -*-
"""
Общие функции для эксперимента с фото с телефона (PAD-UFES-20).

MobileNetV2 с явной нормализацией под ImageNet (Rescaling 1/127.5 - 1).
Вход — только изображение (RGB 224×224, PNG), бинарная метка «меланома».
"""

import numpy as np
import tensorflow as tf
from tensorflow import keras

SEED = 42
IMG = (224, 224)
BATCH = 32
MEL_WEIGHT = 20.0


def build_model():
    base = keras.applications.MobileNetV2(input_shape=IMG + (3,),
                                          include_top=False, weights='imagenet')
    base.trainable = False
    inputs = keras.Input(shape=IMG + (3,), name='rgb')
    x = keras.layers.Rescaling(1 / 127.5, offset=-1)(inputs)   # [0,255] -> [-1,1]
    x = base(x, training=False)
    x = keras.layers.GlobalAveragePooling2D()(x)
    x = keras.layers.Dropout(0.3)(x)
    x = keras.layers.Dense(128, activation='relu')(x)
    x = keras.layers.Dropout(0.3)(x)
    out = keras.layers.Dense(1, activation='sigmoid', name='melanoma_score')(x)
    return keras.Model(inputs, out, name='phone_melanoma'), base


def set_finetune_trainable(base):
    base.trainable = True
    for layer in base.layers[:-35]:
        layer.trainable = False
    for layer in base.layers:
        if isinstance(layer, keras.layers.BatchNormalization):
            layer.trainable = False


def make_dataset(part, training=False, batch=BATCH):
    """part: DataFrame с 'path' и 'is_mel'. Вход — только изображение (PNG)."""
    paths = part['path'].to_numpy(dtype=str)
    labels = part['is_mel'].to_numpy(dtype=np.float32)
    aug = keras.Sequential([
        keras.layers.RandomFlip('horizontal_and_vertical', seed=SEED),
        keras.layers.RandomRotation(0.15, seed=SEED + 1),
        keras.layers.RandomZoom((-0.15, 0.15), seed=SEED + 2),
        keras.layers.RandomTranslation(0.08, 0.08, seed=SEED + 3),
        keras.layers.RandomContrast(0.15, seed=SEED + 4),
        keras.layers.RandomBrightness(0.15, seed=SEED + 5),
    ])
    ds = tf.data.Dataset.from_tensor_slices((paths, labels))

    def decode(path, label):
        rgb = tf.image.decode_png(tf.io.read_file(path), channels=3)
        rgb = tf.image.resize(rgb, IMG, method='bilinear')
        return rgb, label

    ds = ds.map(decode, num_parallel_calls=tf.data.AUTOTUNE)
    if training:
        ds = ds.cache().shuffle(len(part), seed=SEED, reshuffle_each_iteration=True)
    ds = ds.batch(batch)
    if training:
        ds = ds.map(lambda imgs, labs: (aug(imgs, training=True), labs))
    return ds.prefetch(tf.data.AUTOTUNE)


def predict_scores(model, part, batch=BATCH):
    ds = make_dataset(part, training=False, batch=batch)
    scores = model.predict(ds, verbose=0).ravel()
    if not np.isfinite(scores).all():
        raise ValueError('Модель вернула некорректный балл.')
    return scores


def select_threshold(scores, dx, is_benign, fp_frac=0.10):
    """Порог по доле ложных сигналов на доброкачественных. Возвращает
    (threshold, mel_found, fp). Критерий: max MEL при FP <= fp_frac * benign."""
    scores = scores.astype(np.float64)
    dx = np.asarray(dx)
    is_benign = np.asarray(is_benign)
    is_mel = dx == 'MEL'
    fp_limit = int(is_benign.sum() * fp_frac)
    best_key = (0, 0, float(np.nextafter(1.0, np.inf)))
    for t in np.unique(scores):
        pred = scores >= t
        fp = int((pred & is_benign).sum())
        mel = int((pred & is_mel).sum())
        if fp > fp_limit:
            continue
        key = (mel, -fp, t)
        if key > best_key:
            best_key = key
    mel, neg_fp, threshold = best_key
    return threshold, mel, -neg_fp
