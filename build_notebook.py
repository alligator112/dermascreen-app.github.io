# -*- coding: utf-8 -*-
"""
Генератор Colab-ноутбука DermaScreen_Colab.ipynb.

Запуск:  python build_notebook.py
Создаёт валидный .ipynb с полным пайплайном: данные → EDA → обучение (GPU)
→ оценка → сохранение модели и конфига → экспорт в TensorFlow.js.
"""

import json
import os

CELLS = []


def md(text):
    CELLS.append({"cell_type": "markdown", "metadata": {}, "source": text})


def code(text):
    CELLS.append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": text,
    })


# ---------------------------------------------------------------------------
md("""# 🤖 ДермаСкрин — обучение нейросети в Google Colab (GPU)

Этот ноутбук выполняет **весь пайплайн** проекта от начала до конца:

1. скачивает датасет **HAM10000** (10 015 дерматоскопических снимков);
2. делает **EDA** — анализ данных и наглядные графики;
3. **обучает** нейросеть на **бесплатном GPU T4** (transfer learning + fine-tuning);
4. выводит **все метрики**: ROC-AUC, precision/recall, матрицу ошибок, кривые;
5. сохраняет модель и конфиг для веб-приложения, а также опционально — версию для браузера (TensorFlow.js).

> ⚠️ Это учебный прототип, **НЕ** медицинский прибор и не диагноз.

## Перед запуском (обязательно)

1. Меню **Среда выполнения → Сменить среду выполнения**.
2. В поле «Аппаратный ускоритель» выберите **T4 GPU** → «Сохранить».
3. Запускайте ячейки по порядку клавишами **Shift+Enter**.""")

# ---------------------------------------------------------------------------
code("""import os, sys, json, time, glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras

print("Python:    ", sys.version.split()[0])
print("TensorFlow:", tf.__version__)
print("Keras:     ", keras.__version__)

gpus = tf.config.list_physical_devices('GPU')
if gpus:
    print("GPU найдено:", [g.name for g in gpus])
    for g in gpus:
        tf.config.experimental.set_memory_growth(g, True)
else:
    print("ВНИМАНИЕ: GPU не найден!")
    print("Включите его: Среда выполнения → Сменить среду выполнения → T4 GPU.")

plt.rcParams['figure.dpi'] = 100
print("Готово. Все библиотеки подключены.")""")

# ---------------------------------------------------------------------------
code("""# Устанавливаем недостающее (быстро, TensorFlow НЕ переустанавливаем)
!pip install -q huggingface_hub""")

# ---------------------------------------------------------------------------
code("""# =====================================================================
# НАСТРОЙКИ (можно менять)
# =====================================================================
IMG_SIZE = (224, 224)          # размер входа модели
BATCH_SIZE = 32                # размер мини-батча
SEED = 42                      # фиксируем случайность для воспроизводимости

# Классы «высокого риска» (опасные) — остальные считаем «низким риском»
HIGH_RISK = {'mel', 'bcc', 'akiec'}

# Архитектура (backbone). Рекомендую оставить efficientnet_v2_s:
#   'efficientnet_v2_s' — сильно лучше MobileNetV2, быстро на T4 (рекомендую)
#   'efficientnet_b3'   — ещё точнее, чуть медленнее
#   'convnext_tiny'     — современная альтернатива
#   'mobilenet_v2'      — маленькая, для быстрого демо / экспорта в браузер
BACKBONE = 'efficientnet_v2_s'

HEAD_EPOCHS = 15               # эпох этапа 1 (обучаем только «голову»)
HEAD_LR = 1e-3                 # learning rate этапа 1
FT_EPOCHS = 8                  # этап 2 (fine-tuning): короче, чтобы не переобучиться
FT_LR = 1e-4                   # LR этапа 2: выше прежнего 1e-5 (тот был слишком мал)
MAX_CLASS_WEIGHT = 2.0         # как в рабочей локальной модели (3.0 перекашивал)
USE_MIXED_PRECISION = False    # float32 надёжнее; float16 мог вносить шум

print("Конфигурация:")
print("  backbone =", BACKBONE)
print("  img_size =", IMG_SIZE)
print("  batch    =", BATCH_SIZE)""")

# ---------------------------------------------------------------------------
code("""# =====================================================================
# 1. Скачивание датасета HAM10000 (зеркало Hugging Face)
# =====================================================================
from huggingface_hub import snapshot_download

DATA_DIR = '/content/ham10000'
os.makedirs(DATA_DIR, exist_ok=True)

if not os.path.exists(os.path.join(DATA_DIR, 'HAM10000_metadata.csv')):
    print("Скачиваем HAM10000 (около 3.5 ГБ, займёт несколько минут)...")
    snapshot_download(
        repo_id="ShiroOnigami23/skin-cancer-ham10000-dataset",
        repo_type="dataset",
        local_dir=DATA_DIR,
        allow_patterns=[
            "HAM10000_images_part_1/*.jpg",
            "HAM10000_images_part_2/*.jpg",
            "HAM10000_metadata.csv",
        ],
        max_workers=16,
    )
    print("Скачано.")
else:
    print("Датасет уже скачан.")

print("Содержимое DATA_DIR:", sorted(os.listdir(DATA_DIR)))""")

# ---------------------------------------------------------------------------
code("""# =====================================================================
# 2. Сборка таблицы: путь к файлу + метка риска
# =====================================================================
META_CSV = os.path.join(DATA_DIR, 'HAM10000_metadata.csv')
df = pd.read_csv(META_CSV)

def find_image(image_id):
    for part in ['HAM10000_images_part_1', 'HAM10000_images_part_2']:
        p = os.path.join(DATA_DIR, part, image_id + '.jpg')
        if os.path.exists(p):
            return p
    return None

df['filepath'] = df['image_id'].apply(find_image)
df = df[df['filepath'].notna()].reset_index(drop=True)
df['label'] = df['dx'].apply(lambda x: 1 if x in HIGH_RISK else 0)

print("Всего снимков:", len(df))
print()
print("Распределение по диагнозам (dx):")
print(df['dx'].value_counts())
print()
print("Распределение по группам риска:")
print(df['label'].map({0: 'низкий риск', 1: 'высокий риск'}).value_counts())
print()
print(df.head())""")

# ---------------------------------------------------------------------------
code("""# =====================================================================
# 3. EDA — распределение классов
# =====================================================================
fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))

df['dx'].value_counts().plot(kind='bar', ax=axes[0], color='#4f8bf9')
axes[0].set_title('Классы HAM10000 (диагноз dx)')
axes[0].set_xlabel('')
axes[0].set_ylabel('снимков')
axes[0].grid(axis='y', alpha=0.3)

risk = df['label'].map({0: 'низкий риск', 1: 'высокий риск'}).value_counts()
risk.plot(kind='bar', ax=axes[1], color=['#16a34a', '#dc2626'])
axes[1].set_title('Группы риска (бинарная задача)')
axes[1].set_xlabel('')
axes[1].set_ylabel('снимков')
axes[1].grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.show()""")

# ---------------------------------------------------------------------------
code("""# =====================================================================
# 4. EDA — примеры снимков каждого класса
# =====================================================================
classes = ['mel', 'bcc', 'akiec', 'nv', 'bkl', 'df', 'vasc']
fig, axes = plt.subplots(2, 4, figsize=(15, 7.5))
axes = axes.ravel()

for i, c in enumerate(classes):
    sample = df[df['dx'] == c].iloc[0]
    img = plt.imread(sample['filepath'])
    axes[i].imshow(img)
    axes[i].set_title(f"{c}  (n={len(df[df['dx'] == c])})", fontsize=12)
    axes[i].axis('off')

axes[7].axis('off')
plt.suptitle('Примеры снимков по классам HAM10000', fontsize=14)
plt.tight_layout()
plt.show()""")

# ---------------------------------------------------------------------------
code("""# =====================================================================
# 5. Стратифицированное разбиение train / val / test
# =====================================================================
from sklearn.model_selection import train_test_split

train_df, test_df = train_test_split(
    df, test_size=0.20, stratify=df['label'], random_state=SEED)
train_df, val_df = train_test_split(
    train_df, test_size=0.15, stratify=train_df['label'], random_state=SEED)

print(f"train = {len(train_df)}  |  val = {len(val_df)}  |  test = {len(test_df)}")

# Вес редкого класса (высокий риск встречается реже) — против дисбаланса
n_neg = int((train_df['label'] == 0).sum())
n_pos = int((train_df['label'] == 1).sum())
class_weight = {0: 1.0, 1: min(n_neg / n_pos, MAX_CLASS_WEIGHT)}
print("class_weight =", class_weight)""")

# ---------------------------------------------------------------------------
code("""# =====================================================================
# 6. Конвейер данных (tf.data) + аугментация
#    ВАЖНО: подаём пиксели в диапазоне [0, 255], без /255 —
#    нормализацию выполняет сама модель (см. build_model ниже).
# =====================================================================
def load_image(path):
    img = tf.io.read_file(path)
    img = tf.image.decode_jpeg(img, channels=3)
    img = tf.image.resize(img, IMG_SIZE)
    return tf.cast(img, tf.float32)            # [0, 255]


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
print("Конвейеры данных готовы.")""")

# ---------------------------------------------------------------------------
code("""# =====================================================================
# 7. Модель: transfer learning
#    MobileNetV2 не содержит внутреннего Rescaling, поэтому добавляем его
#    вручную; остальные backbone нормализуют вход сами. Итог единый:
#    на вход модели подаются сырые пиксели [0, 255].
# =====================================================================
def build_model(backbone, img_size, trainable_base=False):
    shape = img_size + (3,)

    if backbone == 'mobilenet_v2':
        base = keras.applications.MobileNetV2(
            input_shape=shape, include_top=False, weights='imagenet')
        needs_rescale = True
    elif backbone == 'efficientnet_v2_s':
        base = keras.applications.EfficientNetV2S(
            input_shape=shape, include_top=False, weights='imagenet')
        needs_rescale = False
    elif backbone == 'efficientnet_b3':
        base = keras.applications.EfficientNetB3(
            input_shape=shape, include_top=False, weights='imagenet')
        needs_rescale = False
    elif backbone == 'convnext_tiny':
        base = keras.applications.ConvNeXtTiny(
            input_shape=shape, include_top=False, weights='imagenet')
        needs_rescale = False
    else:
        raise ValueError("Неизвестный backbone: " + str(backbone))

    base.trainable = trainable_base

    inputs = keras.Input(shape=shape)
    if needs_rescale:
        x = keras.layers.Rescaling(1. / 127.5, offset=-1.0)(inputs)  # [0,255] -> [-1,1]
    else:
        x = inputs
    x = base(x, training=False)
    x = keras.layers.GlobalAveragePooling2D()(x)
    x = keras.layers.Dropout(0.3)(x)
    x = keras.layers.Dense(256, activation='relu')(x)
    x = keras.layers.Dropout(0.3)(x)
    out = keras.layers.Dense(1, activation='sigmoid', dtype='float32')(x)
    return keras.Model(inputs, out), base


if USE_MIXED_PRECISION and gpus:
    keras.mixed_precision.set_global_policy('mixed_float16')
    print("Mixed precision (float16) включён.")

model, base = build_model(BACKBONE, IMG_SIZE, trainable_base=False)
model.summary(show_trainable=True)

METRICS = ['accuracy',
           keras.metrics.Precision(name='precision'),
           keras.metrics.Recall(name='recall'),
           keras.metrics.AUC(name='auc')]

model.compile(optimizer=keras.optimizers.Adam(HEAD_LR),
              loss='binary_crossentropy', metrics=METRICS)

callbacks = [
    keras.callbacks.EarlyStopping(monitor='val_auc', patience=5, mode='max',
                                  verbose=1, restore_best_weights=True),
    keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.3,
                                      patience=3, min_lr=1e-7, verbose=1),
]""")

# ---------------------------------------------------------------------------
code("""# =====================================================================
# 8. ЭТАП 1 — обучаем только «голову» (база заморожена)
# =====================================================================
print("=== ЭТАП 1: обучение головы ===")
hist1 = model.fit(train_ds, validation_data=val_ds, epochs=HEAD_EPOCHS,
                  class_weight=class_weight, callbacks=callbacks, verbose=1)

best_auc1 = max(hist1.history['val_auc'])
best_ep1 = int(np.argmax(hist1.history['val_auc'])) + 1
print(f"Этап 1 завершён. Лучший val_auc = {best_auc1:.4f} (эпоха {best_ep1})")

# Резервная копия «только голова» — на случай, если fine-tuning ухудшит результат
os.makedirs('/content/dermascreen_output', exist_ok=True)
model.save('/content/dermascreen_output/skin_model_headonly.keras')
print("Резервная копия (без fine-tuning): skin_model_headonly.keras")""")

# ---------------------------------------------------------------------------
code("""# =====================================================================
# 9. ЭТАП 2 — fine-tuning (размораживаем базу, малый LR)
# =====================================================================
print("=== ЭТАП 2: fine-tuning базы ===")
base.trainable = True
model.compile(optimizer=keras.optimizers.Adam(FT_LR),
              loss='binary_crossentropy', metrics=METRICS)
hist2 = model.fit(train_ds, validation_data=val_ds, epochs=FT_EPOCHS,
                  class_weight=class_weight, callbacks=callbacks, verbose=1)

best_auc2 = max(hist2.history['val_auc'])
best_ep2 = int(np.argmax(hist2.history['val_auc'])) + 1
print(f"Этап 2 завершён. Лучший val_auc = {best_auc2:.4f} (эпоха {best_ep2})")
print(f"Сравнение: этап 1 = {best_auc1:.4f}  ->  этап 2 = {best_auc2:.4f}")
if best_auc2 < best_auc1:
    print("ВНИМАНИЕ: fine-tuning ухудшил результат — используйте skin_model_headonly.keras")""")

# ---------------------------------------------------------------------------
code("""# =====================================================================
# 10. Кривые обучения
# =====================================================================
def merge_hist(h1, h2):
    out = {}
    for k in h1.history:
        out[k] = list(h1.history[k]) + list(h2.history[k])
    return out

h = merge_hist(hist1, hist2)
epochs = range(1, len(h['loss']) + 1)

fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
ax[0].plot(epochs, h['loss'], label='train')
ax[0].plot(epochs, h['val_loss'], label='val')
ax[0].set_title('Loss')
ax[0].set_xlabel('эпоха')
ax[0].legend()
ax[0].grid(alpha=0.3)

ax[1].plot(epochs, h['auc'], label='train AUC')
ax[1].plot(epochs, h['val_auc'], label='val AUC')
ax[1].set_title('ROC-AUC')
ax[1].set_xlabel('эпоха')
ax[1].legend()
ax[1].grid(alpha=0.3)

plt.tight_layout()
plt.show()""")

# ---------------------------------------------------------------------------
code("""# =====================================================================
# 11. Оценка: порог (max F1) и метрики на тесте
# =====================================================================
from sklearn.metrics import (roc_auc_score, roc_curve, classification_report,
                             confusion_matrix, precision_recall_curve,
                             average_precision_score)

val_labels = val_df['label'].values
val_probs = model.predict(val_ds, verbose=0).ravel()

prec, rec, thr = precision_recall_curve(val_labels, val_probs)
f1 = 2 * prec * rec / (prec + rec + 1e-9)
best_i = int(np.argmax(f1))
best_threshold = float(thr[best_i]) if best_i < len(thr) else 0.5
print("Лучший порог (max F1 на валидации):", round(best_threshold, 4))

test_labels = test_df['label'].values
probs = model.predict(test_ds, verbose=0).ravel()

auc = roc_auc_score(test_labels, probs)
ap = average_precision_score(test_labels, probs)
print("ROC-AUC (test)          :", round(auc, 4))
print("Average Precision (test):", round(ap, 4))

preds = (probs >= best_threshold).astype(int)
print()
print("Матрица ошибок (строки = факт, столбцы = прогноз):")
print(confusion_matrix(test_labels, preds))
print()
print("Classification report (test):")
print(classification_report(test_labels, preds,
                            target_names=['low_risk', 'high_risk'],
                            zero_division=0))""")

# ---------------------------------------------------------------------------
code("""# =====================================================================
# 12. Графики: ROC, Precision-Recall, матрица ошибок
# =====================================================================
fpr, tpr, _ = roc_curve(test_labels, probs)
prec2, rec2, _ = precision_recall_curve(test_labels, probs)
cm = confusion_matrix(test_labels, preds)

fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))

axes[0].plot(fpr, tpr, lw=2, label=f'AUC = {auc:.3f}')
axes[0].plot([0, 1], [0, 1], '--', color='gray')
axes[0].set_xlabel('False Positive Rate')
axes[0].set_ylabel('True Positive Rate')
axes[0].set_title('ROC-кривая')
axes[0].legend()
axes[0].grid(alpha=0.3)

axes[1].plot(rec2, prec2, lw=2, label=f'AP = {ap:.3f}')
axes[1].set_xlabel('Recall')
axes[1].set_ylabel('Precision')
axes[1].set_title('Precision-Recall')
axes[1].legend()
axes[1].grid(alpha=0.3)

im = axes[2].imshow(cm, cmap='Blues')
for i in range(2):
    for j in range(2):
        axes[2].text(j, i, str(cm[i, j]), ha='center', va='center',
                     fontsize=18, fontweight='bold')
axes[2].set_xticks([0, 1]); axes[2].set_yticks([0, 1])
axes[2].set_xticklabels(['low', 'high']); axes[2].set_yticklabels(['low', 'high'])
axes[2].set_xlabel('Прогноз'); axes[2].set_ylabel('Факт')
axes[2].set_title('Матрица ошибок')

plt.tight_layout()
plt.show()""")

# ---------------------------------------------------------------------------
code("""# =====================================================================
# 13. Калибровка шкалы «риск-скор» и сохранение модели + конфига
# =====================================================================
# Шкала 0–100: процентильный ранг вероятности относительно валидации.
q40, q70 = np.percentile(val_probs, [40, 70])
print("Зоны риска (процентили 40/70): low <= %.4f, medium <= %.4f" % (q40, q70))

SAVE_DIR = '/content/dermascreen_output'
os.makedirs(SAVE_DIR, exist_ok=True)
MODEL_PATH = os.path.join(SAVE_DIR, 'skin_model.keras')
CONFIG_PATH = os.path.join(SAVE_DIR, 'config.json')

model.save(MODEL_PATH)

config = {
    'img_size': list(IMG_SIZE),
    'backbone': BACKBONE,
    'class_names': {'0': 'low_risk', '1': 'high_risk'},
    'threshold': best_threshold,
    'preprocess': 'raw_255',   # модель сама нормализует вход [0,255]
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

print("Сохранено:")
print("  модель:", MODEL_PATH)
print("  конфиг:", CONFIG_PATH)""")

# ---------------------------------------------------------------------------
code("""# =====================================================================
# 14. Сохранение на Google Drive (чтобы скачать на свой компьютер)
# =====================================================================
from google.colab import drive
import shutil

try:
    drive.mount('/content/drive')
    DEST = '/content/drive/MyDrive/dermascreen_output'
    shutil.copytree(SAVE_DIR, DEST, dirs_exist_ok=True)
    print("Скопировано на Google Drive:", DEST)
    print("Скачайте оттуда skin_model.keras и config.json и положите в папку 'model'.")
except Exception as e:
    print("Не удалось сохранить на Drive — не страшно, файлы можно скачать прямо из Colab.")
    print("Ошибка:", e)
    print("Файлы лежат в:", SAVE_DIR)""")

# ---------------------------------------------------------------------------
code("""# =====================================================================
# 15. (Опционально) Экспорт в TensorFlow.js для браузерной демки
# =====================================================================
# Это нужно, только если вы показываете сайт без сервера (GitHub Pages).
# Для обычного Flask-приложения этот шаг можно пропустить.
!pip install -q tensorflowjs
import tensorflowjs as tfjs

TFJS_DIR = '/content/dermascreen_output/model_tfjs'
os.makedirs(TFJS_DIR, exist_ok=True)
try:
    tfjs.converters.save_keras_model(model, TFJS_DIR)
    print("TF.js модель сохранена в", TFJS_DIR)
except Exception as e:
    print("Экспорт в TensorFlow.js не удался — НЕ критично для Flask-сайта.")
    print("Ошибка:", e)
    print("Этот шаг можно просто пропустить.")""")

# ---------------------------------------------------------------------------
md("""## ✅ Готово. Что получилось

- Модель и конфиг лежат в `/content/dermascreen_output/` и продублированы на Google Drive.
- Чтобы запустить сайт локально: скачайте `skin_model.keras` и `config.json`, положите их в папку `model/` проекта и запустите `app.py`.

### Сравнение со старой моделью

Старая модель (обучена на CPU, MobileNetV2, с ошибкой предобработки) давала **ROC-AUC ≈ 0.65**. Новая модель с исправленной нормализацией, сильной архитектурой, аугментацией и fine-tuning на GPU должна дать **ROC-AUC ≈ 0.85–0.92**. Точные цифры видны выше в ячейке 11.""")

# ---------------------------------------------------------------------------
# Сборка и запись .ipynb
# ---------------------------------------------------------------------------
nb = {
    "nbformat": 4,
    "nbformat_minor": 0,
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {"name": "python"},
        "colab": {"provenance": [], "name": "DermaScreen_Colab.ipynb"},
    },
    "cells": CELLS,
}

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                   "DermaScreen_Colab.ipynb")
with open(OUT, "w", encoding="utf-8") as f:
    json.dump(nb, f, ensure_ascii=False, indent=1)

print("Создан:", OUT, "| ячеек:", len(CELLS))
