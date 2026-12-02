# -*- coding: utf-8 -*-
"""
Подготовка PAD-UFES-20 для эксперимента с фото с телефона.

Этапы:
1. Метаданные: ключи, счётчики (снимки/образования/пациенты/биопсия) по диагнозам.
2. Сверка файлов с разметкой, битые файлы.
3. Точные и близкие дубликаты (SHA-256 + dHash).
4. Манифест и список исключений.
5. Группировка по пациентам и стратифицированная групповая кросс-валидация.

Запуск:  venv\\Scripts\\python.exe experiments/phone/pad_ufes_prepare.py
"""

import os
import json
import hashlib
import numpy as np
import pandas as pd
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from PIL import Image

BASE = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DATA = os.path.join(BASE, 'data', 'pad_ufes_20')
META = os.path.join(DATA, 'metadata.csv')
IMAGES = os.path.join(DATA, 'images')

DIAG_CATEGORY = {
    'MEL': 'melanoma',
    'BCC': 'skin_cancer',
    'SCC': 'skin_cancer',
    'ACK': 'precancerous',
    'NEV': 'benign',
    'SEK': 'benign',
}
SOURCE = 'PAD-UFES-20 (Mendeley Data v1, CC BY 4.0)'
DHASH_THRESHOLD = 8

POP16 = np.array([bin(i).count('1') for i in range(1 << 16)], dtype=np.uint8)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for c in iter(lambda: f.read(1 << 20), b''):
            h.update(c)
    return h.hexdigest()


def dhash(path, size=8):
    img = Image.open(path).convert('L')
    img = img.resize((size + 1, size), Image.Resampling.LANCZOS)
    a = np.asarray(img, dtype=np.uint8)
    bits = (a[:, 1:] > a[:, :-1]).flatten()
    h = 0
    for b in bits:
        h = (h << 1) | int(b)
    return int(h)


def hash_one(path):
    try:
        return path, sha256_file(path), dhash(path), None
    except Exception as e:  # noqa: BLE001
        return path, None, None, str(e)


def popcount64(x):
    return int(POP16[x & 0xFFFF] + POP16[(x >> 16) & 0xFFFF] +
               POP16[(x >> 32) & 0xFFFF] + POP16[(x >> 48) & 0xFFFF])


def main():
    df = pd.read_csv(META)
    df['lesion_key'] = df['patient_id'].astype(str) + '_' + df['lesion_id'].astype(str)
    df['category'] = df['diagnostic'].map(DIAG_CATEGORY)

    print('=' * 70)
    print('PAD-UFES-20: %d снимков, %d образований (patient,lesion), %d пациентов'
          % (len(df), df['lesion_key'].nunique(), df['patient_id'].nunique()))
    print('=' * 70)

    # счётчики
    rows = []
    for d in ['MEL', 'BCC', 'SCC', 'ACK', 'SEK', 'NEV']:
        sub = df[df['diagnostic'] == d]
        rows.append({'diagnostic': d, 'images': int(len(sub)),
                     'lesions': int(sub['lesion_key'].nunique()),
                     'patients': int(sub['patient_id'].nunique()),
                     'biopsied': int((sub['biopsed'] == True).sum())})
    cnt = pd.DataFrame(rows)
    print(cnt.to_string(index=False))
    cnt.to_csv(os.path.join(DATA, 'counts.csv'), index=False)

    # --- сверка файлов (если снимки извлечены) ---
    exclusions = []
    if os.path.isdir(IMAGES) and len(os.listdir(IMAGES)) > 0:
        print('\nПроверка файлов...')
        hashes = {}
        errors = []
        with ProcessPoolExecutor(max_workers=8) as ex:
            for path, sha, dh, err in ex.map(hash_one,
                                             [os.path.join(IMAGES, i) for i in df['img_id']],
                                             chunksize=32):
                if err:
                    errors.append((os.path.basename(path), err))
                else:
                    hashes[os.path.basename(path)] = (sha, dh)

        # отсутствующие
        missing = df[~df['img_id'].isin(hashes)]
        print('отсутствующих файлов:', len(missing))
        for i in missing['img_id']:
            exclusions.append({'img_id': i, 'reason': 'missing_file'})

        # битые
        for name, err in errors:
            exclusions.append({'img_id': name, 'reason': 'corrupt_file'})

        # точные дубликаты
        sha_map = defaultdict(list)
        for name, (sha, dh) in hashes.items():
            if sha:
                sha_map[sha].append(name)
        exact_dup = [names for names in sha_map.values() if len(names) > 1]
        print('точных дубликатов (групп):', len(exact_dup))

        # близкие дубликаты (dHash)
        names = sorted(hashes)
        dhs = np.array([hashes[n][1] for n in names], dtype=np.uint64)
        near_pairs = []
        for i in range(len(names)):
            xor = np.bitwise_xor(dhs[i], dhs)
            dists = np.array([popcount64(int(x)) for x in xor])
            hits = np.where(dists <= DHASH_THRESHOLD)[0]
            for j in hits:
                if j > i:
                    near_pairs.append((names[i], names[j], int(dists[j])))
        print('близких пар dHash<=%d:' % DHASH_THRESHOLD, len(near_pairs))

        # сохранить дубликаты
        pd.DataFrame([{'sha': s[:16], 'files': n} for s, n in sha_map.items() if len(n) > 1]
                     ).to_csv(os.path.join(DATA, 'exact_duplicates.csv'), index=False)
        pd.DataFrame(near_pairs, columns=['a', 'b', 'distance']).to_csv(
            os.path.join(DATA, 'near_duplicates.csv'), index=False)

        # исключения для точных дубликатов (оставляем первый, остальные исключаем)
        for names in exact_dup:
            for extra in sorted(names)[1:]:
                exclusions.append({'img_id': extra, 'reason': 'exact_duplicate'})
    else:
        print('\nСнимки ещё не извлечены — сверка файлов пропущена.')
        hashes = {}

    # --- манифест ---
    manifest = df[['img_id', 'patient_id', 'lesion_id', 'lesion_key', 'diagnostic',
                   'category', 'biopsed', 'fitspatrick', 'age', 'gender', 'region']].copy()
    manifest['filepath'] = manifest['img_id'].apply(lambda i: os.path.join('images', i))
    manifest['source'] = SOURCE
    manifest = manifest[['img_id', 'filepath', 'patient_id', 'lesion_id', 'lesion_key',
                         'diagnostic', 'category', 'biopsed', 'fitspatrick', 'age',
                         'gender', 'region', 'source']]
    manifest.to_csv(os.path.join(DATA, 'manifest.csv'), index=False)

    ex_df = pd.DataFrame(exclusions)
    if len(ex_df):
        ex_df.to_csv(os.path.join(DATA, 'exclusions.csv'), index=False)
    print('\nИсключений:', len(ex_df))
    print('Манифест:', os.path.join(DATA, 'manifest.csv'))

    # --- групповая кросс-валидация (по пациентам, стратификация по наличию MEL) ---
    patients = df.groupby('patient_id').agg(
        has_mel=('diagnostic', lambda s: int((s == 'MEL').any())),
        n_images=('img_id', 'count')).reset_index()
    patients.to_csv(os.path.join(DATA, 'patients.csv'), index=False)

    from sklearn.model_selection import StratifiedGroupKFold
    n_mel_patients = int(patients['has_mel'].sum())
    folds = min(5, max(2, n_mel_patients))
    sgkf = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=42)
    fold_df = patients[['patient_id']].copy()
    fold_df['fold'] = -1
    for fold, (_, valid_idx) in enumerate(sgkf.split(patients['patient_id'],
                                                     patients['has_mel'],
                                                     groups=patients['patient_id'])):
        fold_df.loc[valid_idx, 'fold'] = fold
    fold_df.to_csv(os.path.join(DATA, 'patient_folds.csv'), index=False)
    print('Кросс-валидация: %d фолдов по пациентам (MEL-пациентов: %d)' % (folds, n_mel_patients))

    summary = {
        'images': int(len(df)), 'lesions': int(df['lesion_key'].nunique()),
        'patients': int(df['patient_id'].nunique()),
        'mel': {'images': int((df['diagnostic'] == 'MEL').sum()),
                'lesions': int(df[df['diagnostic'] == 'MEL']['lesion_key'].nunique()),
                'patients': int(df[df['diagnostic'] == 'MEL']['patient_id'].nunique()),
                'biopsied': int((df[df['diagnostic'] == 'MEL']['biopsed'] == True).sum())},
        'categories': DIAG_CATEGORY,
        'folds': folds, 'mel_patients': n_mel_patients,
        'exclusions': int(len(ex_df)),
    }
    with open(os.path.join(DATA, 'prepare_summary.json'), 'w', encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print('Сводка: data/pad_ufes_20/prepare_summary.json')


if __name__ == '__main__':
    main()
