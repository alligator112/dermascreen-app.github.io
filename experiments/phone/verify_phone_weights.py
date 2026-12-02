# -*- coding: utf-8 -*-
"""
Проверка связи скачанных чекпойнтов и баллов all_fold_predictions.csv.

Для каждого фолда берёт несколько снимков из отложенной части, считает балл
скачанным `fine/epoch-5.keras` и сравнивает с колонкой `score` в CSV.

Запуск:  venv\\Scripts\\python.exe experiments/phone/verify_phone_weights.py
"""

import os
import sys
import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow import keras

BASE = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
RUN = os.path.join(BASE, 'model', 'experiments', 'phone_melanoma', 'phone_cv_v3_colab')
DATA = os.path.join(BASE, 'data', 'pad_ufes_20')
TOL = 1e-4


def main():
    preds = pd.read_csv(os.path.join(RUN, 'all_fold_predictions.csv'))
    ok = True
    for fold in range(5):
        path = os.path.join(RUN, f'fold_{fold}_fine_epoch-5.keras')
        model = keras.models.load_model(path, compile=False)
        sub = preds[preds['fold'] == fold].sample(5, random_state=42)
        diffs = []
        for _, r in sub.iterrows():
            rel = r['filepath'].replace('\\', '/')
            with open(os.path.join(DATA, rel), 'rb') as f:
                raw = f.read()
            img = tf.image.resize(tf.image.decode_png(raw, channels=3), (224, 224), method='bilinear')
            score = float(model(tf.expand_dims(img, 0), training=False)[0, 0])
            diffs.append(abs(score - float(r['score'])))
        mx = max(diffs)
        good = mx <= TOL
        ok = ok and good
        print(('PASS  ' if good else 'FAIL  ') +
              f'fold {fold}: max|pred - csv| = {mx:.6f} (5 снимков)')
    print('\nИТОГ:', 'ALL PASS' if ok else 'ЕСТЬ РАСХОЖДЕНИЯ')
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
