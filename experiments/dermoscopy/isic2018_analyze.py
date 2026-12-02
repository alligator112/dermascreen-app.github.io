# -*- coding: utf-8 -*-
"""Анализ разметки ISIC 2018 Task 3 Test (только таблицы, без снимков)."""
import os
import json
import pandas as pd

BASE = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
GT = os.path.join(BASE, 'data', 'isic2018', 'ISIC2018_Task3_Test_GroundTruth',
                  'ISIC2018_Task3_Test_GroundTruth.csv')
SUPP = os.path.join(BASE, 'data', 'isic2018', 'ISIC2018_Task3_Test_Supplement.csv')
HAM_META = os.path.join(BASE, 'data', 'HAM10000_metadata.csv')
BCN_META = os.path.join(BASE, 'data', 'bcn20000', 'bcn20000_metadata.csv')
OUT = os.path.join(BASE, 'data', 'isic2018', 'isic2018_analysis.json')

gt = pd.read_csv(GT)
supp = pd.read_csv(SUPP)
print('GT shape:', gt.shape, '| SUPP shape:', supp.shape)

# --- диагнозы (one-hot) ---
diag_cols = ['MEL', 'NV', 'BCC', 'AKIEC', 'BKL', 'DF', 'VASC']
diag = gt[diag_cols].idxmax(axis=1)  # столбец с 1.0
gt['diagnosis'] = diag
print('\nСнимков по диагнозам:')
print(gt['diagnosis'].value_counts().to_string())

# --- источники ---
merged = gt.merge(supp, on='image', how='inner', validate='one_to_one')
print('\nСнимков по источникам (dataset):')
print(merged['dataset'].value_counts().to_string())

external = merged[merged['dataset'] == 'external']
print('\nСнимков dataset=external:', len(external))
print(external['diagnosis'].value_counts().to_string())

# --- сверка идентификаторов ---
ham = pd.read_csv(HAM_META)
ham_ids = set(ham['image_id'])
bcn = pd.read_csv(BCN_META)
bcn_ids = set(bcn['bcn_filename'])

isic_ids = set(gt['image'])
print('\nISIC-идентификаторов:', len(isic_ids))
print('Пересечение с HAM image_id:', len(isic_ids & ham_ids))
print('Пересечение с BCN bcn_filename:', len(isic_ids & bcn_ids))

# --- BCN: можно ли сопоставить bcn_filename/lesion_id с ISIC? ---
# ISIC 2018 использует ISIC_xxxxxxx; BCN использует BCN_xxxxx. Прямого пересечения нет.
print('\nПримеры ISIC id:', sorted(isic_ids)[:3])
print('Примеры BCN id:', sorted(bcn_ids)[:3])

summary = {
    'gt_shape': list(gt.shape),
    'supp_shape': list(supp.shape),
    'diagnosis_counts': {k: int(v) for k, v in gt['diagnosis'].value_counts().items()},
    'dataset_counts': {k: int(v) for k, v in merged['dataset'].value_counts().items()},
    'external_counts': {k: int(v) for k, v in external['diagnosis'].value_counts().items()},
    'external_total': int(len(external)),
    'ham_intersection': int(len(isic_ids & ham_ids)),
    'bcn_intersection': int(len(isic_ids & bcn_ids)),
    'isic_ids_total': int(len(isic_ids)),
}
with open(OUT, 'w', encoding='utf-8') as f:
    json.dump(summary, f, ensure_ascii=False, indent=2)
print('\nСохранено:', OUT)
