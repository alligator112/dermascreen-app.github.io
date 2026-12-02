# -*- coding: utf-8 -*-
"""Подбор 4 примеров для демо из test_scores.csv (ветка MEL 4)."""
import json
import os
import pandas as pd

BASE = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
t = pd.read_csv(os.path.join(BASE, 'model', 'experiments', 'mel_reduce_misses',
                             '20261127T045257Z', 'test_scores.csv'))
TH = 0.6230511665344238
t['fired'] = t['experiment'] >= TH

mel = t[t['dx'] == 'mel']
neg = t[t['label'] == 0]

sel = {
    'tp': mel[mel['fired']].sort_values('experiment', ascending=False).iloc[0],
    'fn': mel[~mel['fired']].sort_values('experiment').iloc[0],
    'fp': neg[neg['fired']].sort_values('experiment', ascending=False).iloc[0],
    'tn': neg[~neg['fired']].sort_values('experiment').iloc[0],
}

meta = pd.read_csv(os.path.join(BASE, 'data', 'HAM10000_metadata.csv')).set_index('image_id')

NAMES = {
    'mel': 'Меланома', 'bcc': 'Базальноклеточная карцинома', 'akiec': 'Актинический кератоз',
    'nv': 'Меланоцитарный невус', 'bkl': 'Доброкачественный кератоз',
    'df': 'Дерматофиброма', 'vasc': 'Сосудистое образование',
}
CASES = {
    'tp': {'ru': 'Верный сигнал на меланоме', 'group': 'high'},
    'fn': {'ru': 'Пропуск меланомы', 'group': 'high'},
    'fp': {'ru': 'Ложный сигнал', 'group': 'low'},
    'tn': {'ru': 'Верное отсутствие сигнала', 'group': 'low'},
}

manifest = {'source': {
    'name': 'HAM10000',
    'citation': 'Tschandl P., Rosendahl C., Kittler H. The HAM10000 dataset. Sci. Data 5, 180161 (2018).',
    'license': 'CC BY-NC 4.0 — некоммерческое использование с указанием авторства',
}, 'threshold': TH, 'examples': []}

for key, r in sel.items():
    image_id = r['image_id']
    dx = r['dx']
    lid = meta.loc[image_id, 'lesion_id'] if image_id in meta.index else ''
    entry = {
        'key': key, 'image_id': image_id, 'lesion_id': lid, 'dx': dx,
        'name_ru': NAMES[dx], 'case_ru': CASES[key]['ru'], 'group': CASES[key]['group'],
        'expected_fired': bool(r['fired']), 'expected_score': float(r['experiment']),
    }
    manifest['examples'].append(entry)
    print('%-24s %s dx=%-6s score=%.5f fired=%s lesion=%s файл=%s' % (
        key, image_id, dx, r['experiment'], bool(r['fired']), lid,
        os.path.exists(os.path.join(BASE, 'data', 'images', image_id + '.jpg'))))

out = os.path.join(os.path.dirname(__file__), 'demo_examples.json')
with open(out, 'w', encoding='utf-8') as f:
    json.dump(manifest, f, ensure_ascii=False, indent=2)
print('Сохранено:', out)
