# -*- coding: utf-8 -*-
"""
Локальное обучение нейросети «ДермаСкрин» (CPU) с ИСПРАВЛЕННОЙ предобработкой.

Ключевое отличие от старого train.py: старый код делал x/255 + preprocess_input
(двойная нормализация, пиксели схлопывались в [-1, -0.99] → AUC 0.65).
Здесь на вход модели подаются СЫРЫЕ пиксели [0, 255], а нормализацию выполняет
слой Rescaling внутри модели. Модель на выходе принимает [0, 255] — ровно так,
как в исходном варианте Flask.

Запуск:  python train_local.py
Выход:   model/skin_model.keras  +  model/config.json
"""

import os
import json
import time
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from sklearn.model_selection import train_test_split
from sklearn.metrics import (roc_auc_score, roc_curve, classification_report,
                             confusion_matrix, precision_recall_curve,
                             average_precision_score)

# ----------------------------------------------------------------------
# Конфигурация
# ----------------------------------------------------------------------
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DATA_DIR = os.path.join(BASE_DIR, 'data')
METADATA_CSV = os.path.join(DATA_DIR, 'HAM10000_metadata.csv')
IMAGES_DIR = os.path.join(DATA_DIR, 'images')
MODEL_DIR = os.path.join(BASE_DIR, 'model')
MODEL_PATH = os.path.join(MODEL_DIR, 'skin_model.keras')
CONFIG_PATH = os.path.join(MODEL_DIR, 'config.json')

IMG_SIZE = (224, 224)
BATCH_SIZE = 32
SEED = 42
BACKBONE = 'mobilenet_v2'          # быстрая и проверенная архитектура для CPU

HEAD_EPOCHS = 10                   # этап 1: обучаем только голову
HEAD_LR = 1e-3
FT_EPOCHS = 6                      # этап 2: fine-tuning всей сети
FT_LR = 1e-5
MAX_CLASS_WEIGHT = 2.0

HIGH_RISK = {'mel', 'bcc', 'akiec'}

os.makedirs(MODEL_DIR, exist_ok=True)
tf.keras.utils.set_random_seed(SEED)
np.random.seed(SEED)

t_start = time.time()
print('=' * 60)
print('ДермаСкрин — локальное обучение (CPU), исправленная предобработка')
print('=' * 60)

# ----------------------------------------------------------------------
# 1. Данные
# ----------------------------------------------------------------------
df = pd.read_csv(METADATA_CSV)
df['label'] = df['dx'].apply(lambda x: 1 if x in HIGH_RISK else 0)
df['filepath'] = df['image_id'].apply(lambda i: os.path.join(IMAGES_DIR, i + '.jpg'))
df = df[df['filepath'].apply(os.path.exists)].reset_index(drop=True)
print('Снимков на диске:', len(df))
print('Группы риска:', df['label'].value_counts().to_dict())

# ----------------------------------------------------------------------
# 2. Разбиение
# ----------------------------------------------------------------------
train_df, test_df = train_test_split(df, test_size=0.20, stratify=df['label'],
                                     random_state=SEED)
train_df, val_df = train_test_split(train_df, test_size=0.15,
                                    stratify=train_df['label'], random_state=SEED)
print(f'train={len(train_df)}  val={len(val_df)}  test={len(test_df)}')

n_neg = int((train_df['label'] == 0).sum())
n_pos = int((train_df['label'] == 1).sum())
class_weight = {0: 1.0, 1: min(n_neg / n_pos, MAX_CLASS_WEIGHT)}
print('class_weight =', class_weight)

# ----------------------------------------------------------------------
# 3. Конвейер данных (пиксели [0,255], нормализация — внутри модели)
# ----------------------------------------------------------------------
def load_image(path):
    img = tf.io.read_file(path)
    img = tf.image.decode_jpeg(img, channels=3)
    img = tf.image.resize(img, IMG_SIZE)
    return tf.cast(img, tf.float32)                 # [0, 255]


augmenter = keras.Sequential([
    keras.layers.RandomFlip('horizontal_and_vertical'),
    keras.layers.RandomRotation(0.2),
    keras.layers.RandomZoom((-0.2, 0.2)),
    keras.layers.RandomTranslation(0.1, 0.1),
    keras.layers.RandomContrast(0.2),
    keras.layers.RandomBrightness(0.2),
])


def make_dataset(data_df, shuffle=False, augment=False):
    paths = data_df['filepath'].values
    labels = data_df['label'].values.astype(np.float32)

    def proc(p, l):
        img = load_image(p)
        if augment:
            img = augmenter(img, training=True)
        return img, l

    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    ds = ds.map(proc, num_parallel_calls=tf.data.AUTOTUNE)
    if shuffle:
        ds = ds.shuffle(2048)
    return ds.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)


train_ds = make_dataset(train_df, shuffle=True, augment=True)
val_ds = make_dataset(val_df)
test_ds = make_dataset(test_df)

# ----------------------------------------------------------------------
# 4. Модель (MobileNetV2 + встроенный Rescaling: вход [0,255])
# ----------------------------------------------------------------------
base = keras.applications.MobileNetV2(input_shape=IMG_SIZE + (3,),
                                      include_top=False, weights='imagenet')
base.trainable = False

inputs = keras.Input(shape=IMG_SIZE + (3,))
x = keras.layers.Rescaling(1. / 127.5, offset=-1.0)(inputs)   # [0,255] -> [-1,1]
x = base(x, training=False)
x = keras.layers.GlobalAveragePooling2D()(x)
x = keras.layers.Dropout(0.3)(x)
x = keras.layers.Dense(256, activation='relu')(x)
x = keras.layers.Dropout(0.3)(x)
outputs = keras.layers.Dense(1, activation='sigmoid')(x)
model = keras.Model(inputs, outputs)

METRICS = ['accuracy',
           keras.metrics.Precision(name='precision'),
           keras.metrics.Recall(name='recall'),
           keras.metrics.AUC(name='auc')]


def make_callbacks():
    return [
        keras.callbacks.EarlyStopping(monitor='val_auc', patience=3, mode='max',
                                      verbose=1, restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5,
                                          patience=2, min_lr=1e-7, verbose=1),
    ]


# ----------------------------------------------------------------------
# 5. Этап 1: голова
# ----------------------------------------------------------------------
print('\n=== ЭТАП 1: обучение головы (база заморожена) ===')
model.compile(optimizer=keras.optimizers.Adam(HEAD_LR),
              loss='binary_crossentropy', metrics=METRICS)
hist1 = model.fit(train_ds, validation_data=val_ds, epochs=HEAD_EPOCHS,
                  class_weight=class_weight, callbacks=make_callbacks(), verbose=1)

# ----------------------------------------------------------------------
# 6. Этап 2: fine-tuning
# ----------------------------------------------------------------------
print('\n=== ЭТАП 2: fine-tuning базы ===')
base.trainable = True
model.compile(optimizer=keras.optimizers.Adam(FT_LR),
              loss='binary_crossentropy', metrics=METRICS)
hist2 = model.fit(train_ds, validation_data=val_ds, epochs=FT_EPOCHS,
                  class_weight=class_weight, callbacks=make_callbacks(), verbose=1)

# ----------------------------------------------------------------------
# 7. Оценка
# ----------------------------------------------------------------------
val_labels = val_df['label'].values
val_probs = model.predict(val_ds, verbose=0).ravel()
prec, rec, thr = precision_recall_curve(val_labels, val_probs)
f1 = 2 * prec * rec / (prec + rec + 1e-9)
best_i = int(np.argmax(f1))
best_threshold = float(thr[best_i]) if best_i < len(thr) else 0.5

test_labels = test_df['label'].values
probs = model.predict(test_ds, verbose=0).ravel()
auc = roc_auc_score(test_labels, probs)
ap = average_precision_score(test_labels, probs)
preds = (probs >= best_threshold).astype(int)

print('\n' + '=' * 60)
print('РЕЗУЛЬТАТЫ (test)')
print('=' * 60)
print('ROC-AUC           :', round(auc, 4))
print('Average Precision :', round(ap, 4))
print('Порог (max F1)    :', round(best_threshold, 4))
print('Матрица ошибок (строки=факт, столбцы=прогноз):')
print(confusion_matrix(test_labels, preds))
print('\nClassification report:')
print(classification_report(test_labels, preds,
                            target_names=['low_risk', 'high_risk'],
                            zero_division=0))

# ----------------------------------------------------------------------
# 8. Сохранение
# ----------------------------------------------------------------------
q40, q70 = np.percentile(val_probs, [40, 70])
model.save(MODEL_PATH)
config = {
    'img_size': list(IMG_SIZE),
    'backbone': BACKBONE,
    'class_names': {'0': 'low_risk', '1': 'high_risk'},
    'threshold': best_threshold,
    'preprocess': 'raw_255',
    'roc_auc': float(auc),
    'average_precision': float(ap),
    'high_risk_codes': sorted(HIGH_RISK),
    'low_risk_codes': sorted({'nv', 'bkl', 'df', 'vasc'}),
    'zones': {
        'low':    {'max': round(float(q40), 6), 'label': 'Низкий риск', 'color': 'green'},
        'medium': {'max': round(float(q70), 6), 'label': 'Средний риск (пограничная зона)', 'color': 'yellow'},
        'high':   {'max': 1.0, 'label': 'Высокий риск', 'color': 'red'},
    },
    'reference_probs': sorted(round(float(x), 6) for x in val_probs),
}
with open(CONFIG_PATH, 'w', encoding='utf-8') as f:
    json.dump(config, f, ensure_ascii=False, indent=2)

print('\nСохранено:', MODEL_PATH)
print('Сохранено:', CONFIG_PATH)
print('ROC-AUC =', round(auc, 4), '| время обучения =', round(time.time() - t_start, 1), 'с')
print('TRAINING_DONE')
