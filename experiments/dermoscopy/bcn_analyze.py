# -*- coding: utf-8 -*-
"""Анализ метаданных BCN20000. Запуск: venv\\Scripts\\python.exe experiments/dermoscopy/bcn_analyze.py"""
import os
import json
import pandas as pd

BASE = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
CSV = os.path.join(BASE, 'data', 'bcn20000', 'bcn20000_metadata.csv')

df = pd.read_csv(CSV)
print('shape:', df.shape)
print('columns:', list(df.columns))

# --- дубли bcn_filename ---
dup = df['bcn_filename'].duplicated()
print('\nДублей bcn_filename:', int(dup.sum()))
if dup.any():
    print(df[df['bcn_filename'].duplicated(keep=False)].sort_values('bcn_filename').head(20).to_string())

# --- пропуски по колонкам ---
print('\nПропуски (NaN) по колонкам:')
print(df.isna().sum().to_string())

# --- пустые строки ---
print('\nПустых строк в bcn_filename:', int(df['bcn_filename'].isna().sum()))
print('Пустых lesion_id:', int(df['lesion_id'].isna().sum()))

# --- противоречивые диагнозы внутри одного образования ---
g = df.groupby('lesion_id')['diagnosis'].apply(lambda s: sorted(set(s.dropna())))
conf = {k: v for k, v in g.items() if len(v) > 1}
print('\nОбразований с разными диагнозами:', len(conf))
for k, v in list(conf.items())[:20]:
    print('   ', k, v)

# --- снимки и образования по диагнозам ---
print('\nДиагноз | снимков | образований')
for d in ['MEL', 'NV', 'BCC', 'BKL', 'AK', 'SCC', 'DF', 'VASC']:
    sub = df[df['diagnosis'] == d]
    print('   %-5s | %6d | %6d' % (d, len(sub), sub['lesion_id'].nunique()))

n_les = df['lesion_id'].nunique()
n_multi = int((df.groupby('lesion_id').size() > 1).sum())
print('\nВсего снимков:', len(df))
print('Всего образований (lesion_id):', n_les)
print('Образований с несколькими снимками:', n_multi)

# --- распределение по split (авторское разбиение) ---
print('\nsplit:', df['split'].value_counts().to_dict())

summary = {
    'rows': int(len(df)),
    'columns': list(df.columns),
    'diagnosis_images': {k: int(v) for k, v in df['diagnosis'].value_counts().items()},
    'diagnosis_lesions': {d: int(df[df['diagnosis'] == d]['lesion_id'].nunique())
                          for d in df['diagnosis'].dropna().unique()},
    'duplicate_bcn_filename': int(dup.sum()),
    'missing': {k: int(v) for k, v in df.isna().sum().items()},
    'conflicting_dx_lesions': len(conf),
    'lesions_total': int(n_les),
    'lesions_multi_image': int(n_multi),
    'split': {k: int(v) for k, v in df['split'].value_counts().items()},
}
os.makedirs(os.path.join(BASE, 'data', 'bcn20000'), exist_ok=True)
with open(os.path.join(BASE, 'data', 'bcn20000', 'metadata_summary.json'), 'w', encoding='utf-8') as f:
    json.dump(summary, f, ensure_ascii=False, indent=2)
print('\nСводка сохранена: data/bcn20000/metadata_summary.json')
