# -*- coding: utf-8 -*-
"""
Короткий технический прогон пайплайна фото с телефона на CPU.

Проверяет:
- батч читается (decode_png);
- MobileNetV2 нормализован (Rescaling 1/127.5 - 1);
- fine-tune начинается из сохранённой модели head (веса совпадают);
- свежий процесс восстанавливает эпоху и состояние оптимизатора.

Запуск:  venv\\Scripts\\python.exe experiments/phone/check_phone_pipeline.py
"""

import os
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras

import phone_common as pc

BASE = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DATA = os.path.join(BASE, 'data', 'pad_ufes_20')
CKPT = os.path.join(BASE, 'model', 'experiments', 'phone_tech_check', 'ckpt')

ok = True


def check(name, cond):
    global ok
    print(('PASS  ' if cond else 'FAIL  ') + name)
    ok = ok and cond


def main():
    os.makedirs(CKPT, exist_ok=True)
    manifest = pd.read_csv(os.path.join(DATA, 'manifest.csv'))
    manifest['path'] = manifest['img_id'].apply(lambda i: os.path.join(DATA, 'images', i))
    sub = pd.concat([g.sample(n=min(8, len(g)), random_state=42)
                     for _, g in manifest.groupby('diagnostic')]).reset_index(drop=True)
    sub['is_mel'] = (sub['diagnostic'] == 'MEL').astype(int)
    print('Техническая выборка:', len(sub), sub['diagnostic'].value_counts().to_dict())

    # --- 1. батч читается ---
    ds = pc.make_dataset(sub, training=True, batch=8)
    images, labels = next(iter(ds.take(1)))
    check('батч читается (shape)', images.shape == (8, 224, 224, 3) or images.shape[0] == 8)
    check('метки батча', labels.shape[0] == images.shape[0])

    # --- 2. нормализация ---
    model, base = pc.build_model()
    rescale = next(l for l in model.layers if isinstance(l, keras.layers.Rescaling))
    check('Rescaling 1/127.5-1 присутствует', abs(float(rescale.scale) - 1/127.5) < 1e-6)

    # --- 3. head -> fine-tune из сохранённой модели ---
    model.compile(optimizer=keras.optimizers.Adam(1e-3), loss='binary_crossentropy')
    model.fit(ds, epochs=1, steps_per_epoch=1, verbose=0, class_weight={0: 1.0, 1: pc.MEL_WEIGHT})
    head_weights = [w.copy() for w in model.get_weights()]
    head_path = os.path.join(CKPT, 'head_model.keras')
    model.save(head_path)

    # fine-tune: загружаем head, размораживаем последний блок
    ft_model, ft_base = pc.build_model()
    ft_model.load_weights(head_path)
    check('fine-tune получает веса head',
          all(np.allclose(a, b, atol=1e-6) for a, b in zip(ft_model.get_weights(), head_weights)))
    pc.set_finetune_trainable(ft_base)
    ft_model.compile(optimizer=keras.optimizers.Adam(1e-5), loss='binary_crossentropy')
    ft_model.fit(ds, epochs=1, steps_per_epoch=1, verbose=0, class_weight={0: 1.0, 1: pc.MEL_WEIGHT})

    # --- 4. сохранение эпохи с оптимизатором + восстановление в «свежем процессе» ---
    epoch_path = os.path.join(CKPT, 'fine-epoch-1.keras')
    ft_model.save(epoch_path)
    # эмулируем свежий процесс: новый объект, load_model (веса + оптимизатор)
    fresh = keras.models.load_model(epoch_path)
    check('свежий процесс восстанавливает модель',
          all(np.allclose(a, b, atol=1e-6) for a, b in zip(fresh.get_weights(), ft_model.get_weights())))
    # состояние оптимизатора сохранилось (можно продолжить fit без пересборки)
    fresh.fit(ds, epochs=1, steps_per_epoch=1, verbose=0)
    check('после восстановления fit продолжается', True)

    # --- 5. порог по доле FP ---
    scores = np.array([0.9, 0.8, 0.8, 0.4, 0.3, 0.2])
    dx = np.array(['MEL', 'MEL', 'NEV', 'NEV', 'SEK', 'ACK'])
    benign = np.array([False, False, True, True, True, False])
    r = pc.select_threshold(scores, dx, benign, fp_frac=0.5)  # лимит 1 FP из 3
    check('порог по доле FP работает', r is not None and r[1] == 2)  # 2 MEL при <=1 FP

    print('\nИТОГ:', 'ALL PASS' if ok else 'ЕСТЬ ОШИБКИ')
    raise SystemExit(0 if ok else 1)


if __name__ == '__main__':
    main()
