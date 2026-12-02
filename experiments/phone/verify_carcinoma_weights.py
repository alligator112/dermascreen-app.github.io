# -*- coding: utf-8 -*-
"""Проверка: скачанные веса воспроизводят баллы CSV (этап 3)."""

import os
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras

BASE = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
RUN = os.path.join(BASE, 'model', 'experiments', 'phone_carcinoma_v1')
WEIGHTS = os.path.join(RUN, 'weights')
IMAGES = os.path.join(BASE, 'data', 'pad_ufes_20', 'images')
DX = ['MEL', 'BCC', 'SCC', 'ACK', 'NEV', 'SEK']

ok = True


def check(name, cond, detail=''):
    global ok
    print(('PASS  ' if cond else 'FAIL  ') + name + (' :: ' + str(detail) if detail else ''))
    ok = ok and bool(cond)


def main():
    for variant in ('multiclass', 'dualhead'):
        model = keras.models.load_model(
            os.path.join(WEIGHTS, f'{variant}_fold_0_fine_epoch-5.keras'), compile=False)
        df = pd.read_csv(os.path.join(RUN, f'{variant}_fold_0_test.csv'))
        sub = df.sample(6, random_state=1)
        dm, dc = [], []
        for _, r in sub.iterrows():
            with open(os.path.join(IMAGES, r['img_id']), 'rb') as f:
                raw = f.read()
            img = tf.image.resize(tf.image.decode_png(raw, channels=3), (224, 224), method='bilinear')
            out = model(tf.expand_dims(img, 0), training=False)
            if variant == 'multiclass':
                p = np.asarray(out, dtype=np.float64)[0]
                mel = float(p[DX.index('MEL')])
                can = float(p[DX.index('BCC')] + p[DX.index('SCC')])
            else:
                mel = float(out[0].numpy()[0, 0])
                can = float(out[1].numpy()[0, 0])
            dm.append(abs(mel - r['mel_score']))
            dc.append(abs(can - r['cancer_score']))
        check(f'{variant}: веса воспроизводят mel_score (6 снимков)',
              max(dm) < 1e-4, f'max diff {max(dm):.2e}')
        check(f'{variant}: веса воспроизводят cancer_score (6 снимков)',
              max(dc) < 1e-4, f'max diff {max(dc):.2e}')
    print('\nИТОГ:', 'ALL PASS' if ok else 'ЕСТЬ РАСХОЖДЕНИЯ')
    raise SystemExit(0 if ok else 1)


if __name__ == '__main__':
    main()
