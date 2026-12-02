# -*- coding: utf-8 -*-
"""Анализ метаданных PAD-UFES-20 (первый этап, до сверки с файлами)."""
import os
import json
import pandas as pd

BASE = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
META = os.path.join(BASE, 'data', 'pad_ufes_20', 'metadata.csv')

df = pd.read_csv(META)
print('shape:', df.shape)
print('columns:', list(df.columns))
print()

# --- уникальность ---
print('дублей img_id:', int(df['img_id'].duplicated().sum()))
print('дублей lesion_id (строк):', int(df['lesion_id'].duplicated().sum()))
print('уникальных lesion_id:', df['lesion_id'].nunique())
print('уникальных patient_id:', df['patient_id'].nunique())

# --- противоречия: один lesion_id с разными diagnostic ---
g = df.groupby('lesion_id')['diagnostic'].apply(lambda s: sorted(set(s)))
conf = {k: v for k, v in g.items() if len(v) > 1}
print('lesion_id с разными диагнозами:', len(conf))
for k, v in list(conf.items())[:10]:
    print('   ', k, v)

# --- один lesion_id с разными patient_id ---
gp = df.groupby('lesion_id')['patient_id'].apply(lambda s: sorted(set(s)))
confp = {k: v for k, v in gp.items() if len(v) > 1}
print('lesion_id с разными пациентами:', len(confp))

# --- один patient_id с несколькими lesion_id ---
multi = df.groupby('patient_id')['lesion_id'].nunique()
print('пациентов с >1 образованиями:', int((multi > 1).sum()))

# --- по диагнозам: снимки / образования / пациенты / биопсия ---
print()
print('%-6s %8s %10s %10s %8s' % ('diag', 'images', 'lesions', 'patients', 'biopsied'))
for d in ['MEL', 'BCC', 'SCC', 'ACK', 'SEK', 'NEV']:
    sub = df[df['diagnostic'] == d]
    n_biop = int(sub['biopsed'].sum()) if sub['biopsed'].dtype == bool else int((sub['biopsed'] == True).sum())
    print('%-6s %8d %10d %10d %8d' % (d, len(sub), sub['lesion_id'].nunique(), sub['patient_id'].nunique(), n_biop))

# --- MEL отдельно ---
mel = df[df['diagnostic'] == 'MEL']
print()
print('MEL: снимков %d, образований %d, пациентов %d, биопсия %d/%d' %
      (len(mel), mel['lesion_id'].nunique(), mel['patient_id'].nunique(),
       int(mel['biopsed'].sum()), len(mel)))

# --- пропуски ---
print()
print('Пропуски (NaN) по ключевым полям:')
print(df[['patient_id', 'lesion_id', 'diagnostic', 'img_id', 'biopsed', 'fitspatrick']].isna().sum().to_string())

# --- сводка ---
summary = {
    'images': int(len(df)),
    'lesions': int(df['lesion_id'].nunique()),
    'patients': int(df['patient_id'].nunique()),
    'diagnostic_counts': {d: int((df['diagnostic'] == d).sum()) for d in df['diagnostic'].unique()},
    'per_diagnostic': {},
    'mel': {'images': int(len(mel)), 'lesions': int(mel['lesion_id'].nunique()),
            'patients': int(mel['patient_id'].nunique()),
            'biopsied': int(mel['biopsed'].sum())},
    'duplicate_img_id': int(df['img_id'].duplicated().sum()),
    'conflicting_dx_lesions': len(conf),
    'conflicting_patient_lesions': len(confp),
}
for d in df['diagnostic'].unique():
    sub = df[df['diagnostic'] == d]
    summary['per_diagnostic'][d] = {
        'images': int(len(sub)), 'lesions': int(sub['lesion_id'].nunique()),
        'patients': int(sub['patient_id'].nunique()),
        'biopsied': int((sub['biopsed'] == True).sum())}
os.makedirs(os.path.join(BASE, 'data', 'pad_ufes_20'), exist_ok=True)
with open(os.path.join(BASE, 'data', 'pad_ufes_20', 'metadata_summary.json'), 'w', encoding='utf-8') as f:
    json.dump(summary, f, ensure_ascii=False, indent=2)
print('\nСохранено: data/pad_ufes_20/metadata_summary.json')
