# -*- coding: utf-8 -*-
"""
Воспроизводимое групповое разбиение HAM10000 для нового эксперимента.

Что делает:
1. Читает data/HAM10000_metadata.csv и проверяет наличие изображений в data/images/.
2. Группирует снимки по lesion_id (все снимки одного образования — в одну часть).
3. Разбивает ОБРАЗОВАНИЯ (а не строки) на train/val/test с ориентиром 68/12/20
   по снимкам, стратифицируя по исходному классу dx (все 7 классов в каждой части).
   seed = 42.
4. Сохраняет списки с полями image_id, lesion_id, dx, label в
   model/experiments/ham10000_grouped_v1/{train,val,test}.csv.
5. Проверяет: полноту, уникальность image_id, наличие всех 7 классов в каждой
   части, отсутствие пересечений lesion_id во всех парах; сообщает о пропавших
   изображениях, дублях image_id и противоречивых dx внутри одного образования.
6. Воспроизводит контрольное число СТАРОГО построчного разбиения: сколько
   тестовых снимков имеют lesion_id, встречающийся в обучении (ожидается 696).
7. Пишет summary.json с размерами, распределением классов и контрольными суммами.

Запуск (из корня проекта):  python split_ham10000.py

Как последующее обучение читает списки:
  - train.csv / val.csv / test.csv — по одному снимку на строку.
  - Изображение лежит в data/images/<image_id>.jpg.
  - label = 1 для {mel, bcc, akiec}, иначе 0.
  - Группировка по lesion_id гарантирует, что снимки одного образования не
    попадают в разные части (независимость по образованиям).
"""

import os
import json
import hashlib
import pandas as pd
import numpy as np
from collections import Counter
from sklearn.model_selection import train_test_split

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
META_CSV = os.path.join(BASE_DIR, 'data', 'HAM10000_metadata.csv')
IMAGES_DIR = os.path.join(BASE_DIR, 'data', 'images')
OUT_DIR = os.path.join(BASE_DIR, 'model', 'experiments', 'ham10000_grouped_v1')

SEED = 42
HIGH_RISK = {'mel', 'bcc', 'akiec'}
ALL_CLASSES = ['mel', 'bcc', 'akiec', 'nv', 'bkl', 'df', 'vasc']


def sha256_of_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(65536), b''):
            h.update(chunk)
    return h.hexdigest()


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    print('=' * 70)
    print('Разбиение HAM10000 по образованиям (seed=%d, ориентир 68/12/20)' % SEED)
    print('=' * 70)

    # --- 1. Метаданные ---
    raw = pd.read_csv(META_CSV)
    n_raw = len(raw)
    print('Строк в метаданных:', n_raw)
    print('Поля метаданных:', list(raw.columns))
    print('Поле пациента (patient_id) отсутствует:', 'patient_id' not in raw.columns)

    # --- дубли image_id ---
    dup_img = raw['image_id'].duplicated().sum()
    if dup_img:
        print('ВНИМАНИЕ: дублей image_id:', dup_img)
    else:
        print('Дублей image_id: 0')

    # --- противоречивые dx внутри одного образования ---
    dx_sets = raw.groupby('lesion_id')['dx'].apply(lambda s: sorted(set(s)))
    conflicts = {lid: dxs for lid, dxs in dx_sets.items() if len(dxs) > 1}
    if conflicts:
        print('ВНИМАНИЕ: образований с противоречивыми dx:', len(conflicts))
        for lid, dxs in list(conflicts.items())[:5]:
            print('   ', lid, dxs)
    else:
        print('Образований с противоречивыми dx: 0')

    # --- 2. Фильтр по наличию изображений ---
    raw['filepath'] = raw['image_id'].apply(lambda i: os.path.join(IMAGES_DIR, i + '.jpg'))
    df = raw[raw['filepath'].apply(os.path.exists)].reset_index(drop=True)
    missing = n_raw - len(df)
    print('Отсутствующих изображений: %d (из %d строк)' % (missing, n_raw))

    df['label'] = df['dx'].apply(lambda x: 1 if x in HIGH_RISK else 0)
    print('Снимков с изображением:', len(df))
    print('Образований (уникальных lesion_id):', df['lesion_id'].nunique())
    print('Образований с несколькими снимками:',
          int((df.groupby('lesion_id').size() > 1).sum()))

    # --- 3. Агрегация по образованиям ---
    lesions = df.groupby('lesion_id').agg(
        dx=('dx', 'first'),
        label=('label', 'first'),
        n_images=('image_id', 'count'),
        images=('image_id', list),
    ).reset_index()

    print('Образований по классам:')
    for c in ALL_CLASSES:
        n_les = int((lesions['dx'] == c).sum())
        n_img = int((df['dx'] == c).sum())
        print('   %-6s %4d образований, %5d снимков' % (c, n_les, n_img))

    # --- 4. Разбиение образований (стратификация по dx) ---
    train_l, test_l = train_test_split(
        lesions, test_size=0.20, stratify=lesions['dx'], random_state=SEED)
    train_l, val_l = train_test_split(
        train_l, test_size=0.15, stratify=train_l['dx'], random_state=SEED)

    def expand(lesion_df):
        rows = []
        for _, r in lesion_df.iterrows():
            for img in r['images']:
                rows.append({'image_id': img, 'lesion_id': r['lesion_id'],
                             'dx': r['dx'], 'label': int(r['label'])})
        return pd.DataFrame(rows).sort_values('image_id').reset_index(drop=True)

    parts = {'train': expand(train_l), 'val': expand(val_l), 'test': expand(test_l)}

    # --- 5. Проверки ---
    print('\n' + '-' * 70)
    print('ПРОВЕРКИ НОВОГО РАЗБИЕНИЯ')
    print('-' * 70)

    sizes = {k: len(v) for k, v in parts.items()}
    total = sum(sizes.values())
    print('Размеры (снимков):', sizes)
    print('Всего снимков в трёх частях:', total, '| исходных:', len(df))

    all_ids = pd.concat([parts['train']['image_id'], parts['val']['image_id'],
                         parts['test']['image_id']])
    print('Уникальных image_id в трёх частях:', all_ids.nunique(),
          '| дублей:', int(all_ids.duplicated().sum()))

    # все 7 классов в каждой части
    class_ok = True
    for name, part in parts.items():
        dxes = set(part['dx'])
        missing_cls = set(ALL_CLASSES) - dxes
        ok = len(missing_cls) == 0
        class_ok = class_ok and ok
        print('   %s: %d классов из 7%s' % (name, len(dxes),
              '' if ok else ' (НЕ хватает: %s)' % sorted(missing_cls)))

    # пересечения lesion_id
    lesion_sets = {k: set(v['lesion_id']) for k, v in parts.items()}
    print('Пересечения lesion_id (должно быть 0 везде):')
    for (a, b) in [('train', 'val'), ('train', 'test'), ('val', 'test')]:
        inter = lesion_sets[a] & lesion_sets[b]
        print('   %s & %s: %d' % (a, b, len(inter)))

    # --- 6. Сохранение ---
    print('\n' + '-' * 70)
    print('СОХРАНЕНИЕ')
    print('-' * 70)
    checksums = {}
    for name in ['train', 'val', 'test']:
        path = os.path.join(OUT_DIR, name + '.csv')
        parts[name].to_csv(path, index=False)
        checksums[name + '.csv'] = sha256_of_file(path)
        print('   %s -> %s (%d строк)' % (name, path, len(parts[name])))

    # распределение классов по частям (для отчёта)
    class_dist = {}
    for name, part in parts.items():
        dist = part['dx'].value_counts().to_dict()
        class_dist[name] = {c: int(dist.get(c, 0)) for c in ALL_CLASSES}
        class_dist[name]['label_high'] = int((part['label'] == 1).sum())
        class_dist[name]['label_low'] = int((part['label'] == 0).sum())

    # --- 7. Контрольное число СТАРОГО разбиения ---
    print('\n' + '-' * 70)
    print('КОНТРОЛЬНОЕ ЧИСЛО СТАРОГО РАЗБИЕНИЯ (по строкам, stratify=label)')
    print('-' * 70)
    tr_o, te_o = train_test_split(df, test_size=0.20, stratify=df['label'],
                                  random_state=SEED)
    tr_o, va_o = train_test_split(tr_o, test_size=0.15, stratify=tr_o['label'],
                                  random_state=SEED)
    old_train_lesions = set(tr_o['lesion_id'])
    old_test_overlap = int(te_o['lesion_id'].isin(old_train_lesions).sum())
    print('Старый тест: %d снимков' % len(te_o))
    print('Снимков теста с lesion_id из обучения (старое разбиение): %d' % old_test_overlap)
    print('(ожидается 696)')

    # --- 8. summary.json ---
    summary = {
        'seed': SEED,
        'split_method': 'grouped by lesion_id, stratified by dx',
        'target': '68/12/20 by images',
        'high_risk_codes': sorted(HIGH_RISK),
        'all_classes': ALL_CLASSES,
        'patient_id_field': 'absent',
        'metadata_rows': n_raw,
        'images_with_file': int(len(df)),
        'missing_images': int(missing),
        'lesions_total': int(df['lesion_id'].nunique()),
        'sizes_images': sizes,
        'class_distribution': class_dist,
        'lesion_id_intersections': {
            'train_val': len(lesion_sets['train'] & lesion_sets['val']),
            'train_test': len(lesion_sets['train'] & lesion_sets['test']),
            'val_test': len(lesion_sets['val'] & lesion_sets['test']),
        },
        'old_split_control': {
            'test_images_with_train_lesion_id': old_test_overlap,
            'expected': 696,
        },
        'checksums': checksums,
    }
    summary_path = os.path.join(OUT_DIR, 'summary.json')
    with open(summary_path, 'w', encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print('\nСводка записана:', summary_path)
    print('Готово.')


if __name__ == '__main__':
    main()
