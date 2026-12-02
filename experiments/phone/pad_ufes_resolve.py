# -*- coding: utf-8 -*-
"""
Разрешение дубликатов PAD-UFES-20 и пересборка манифеста/фолдов.

Правила:
- Точные дубликаты (SHA-256) с одинаковым диагнозом — оставить один, остальные исключить.
- Точные дубликаты с конфликтующими диагнозами — карантин всей группы.
- Межпациентские пары dHash=0 — подтверждённые близкие дубликаты: связать группы
  (union-find), чтобы они попали в один фолд.
- Межпациентские пары dHash 1–2 и пары с MEL — кандидаты для ручной проверки.

Запуск:  venv\\Scripts\\python.exe experiments/phone/pad_ufes_resolve.py
"""

import os
import ast
import json
import numpy as np
import pandas as pd

BASE = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DATA = os.path.join(BASE, 'data', 'pad_ufes_20')
META = os.path.join(DATA, 'metadata.csv')
EXACT = os.path.join(DATA, 'exact_duplicates.csv')
NEAR = os.path.join(DATA, 'near_duplicates.csv')


class UnionFind:
    def __init__(self):
        self.parent = {}

    def find(self, x):
        self.parent.setdefault(x, x)
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def main():
    meta = pd.read_csv(META)
    meta['lesion_key'] = meta['patient_id'].astype(str) + '_' + meta['lesion_id'].astype(str)
    meta['category'] = meta['diagnostic'].map({
        'MEL': 'melanoma', 'BCC': 'skin_cancer', 'SCC': 'skin_cancer',
        'ACK': 'precancerous', 'NEV': 'benign', 'SEK': 'benign'})
    img_diag = meta.set_index('img_id')['diagnostic'].to_dict()

    decisions = []
    exclude = {}   # img_id -> reason

    # --- 1. точные дубликаты ---
    exact = pd.read_csv(EXACT)
    for _, r in exact.iterrows():
        files = ast.literal_eval(r['files'])
        diags = sorted(set(img_diag[f] for f in files))
        if len(diags) == 1:
            # одинаковый диагноз: оставляем первый (по имени), остальные исключаем
            keep = sorted(files)[0]
            for extra in sorted(files)[1:]:
                exclude[extra] = 'exact_duplicate'
            decisions.append({'type': 'exact', 'files': files, 'diags': diags,
                              'action': 'keep_one', 'keep': keep})
        else:
            # конфликт диагнозов: карантин всей группы
            for f in files:
                exclude[f] = 'conflicting_diagnosis_duplicate'
            decisions.append({'type': 'exact', 'files': files, 'diags': diags,
                              'action': 'quarantine'})

    # --- 2. межпациентские dHash=0 — связать группы ---
    near = pd.read_csv(NEAR)
    near['pa'] = near['a'].map(lambda f: meta.set_index('img_id').loc[f, 'patient_id'] if f in meta.set_index('img_id').index else None)
    near['pb'] = near['b'].map(lambda f: meta.set_index('img_id').loc[f, 'patient_id'] if f in meta.set_index('img_id').index else None)
    near['da'] = near['a'].map(img_diag)
    near['db'] = near['b'].map(img_diag)
    cross = near[near['pa'] != near['pb']].copy()

    uf = UnionFind()
    for _, r in cross[cross['distance'] == 0].iterrows():
        uf.union(r['pa'], r['pb'])
    for _, r in cross[cross['distance'] == 0].iterrows():
        decisions.append({'type': 'near_dhash0', 'a': r['a'], 'b': r['b'],
                          'da': r['da'], 'db': r['db'],
                          'action': 'link_groups', 'pa': r['pa'], 'pb': r['pb']})

    # кандидаты dHash 1–2 (не подтверждаем, только сохраняем)
    cand12 = cross[(cross['distance'] >= 1) & (cross['distance'] <= 2)]
    for _, r in cand12.iterrows():
        decisions.append({'type': 'near_dhash1_2_candidate', 'a': r['a'], 'b': r['b'],
                          'distance': int(r['distance']), 'da': r['da'], 'db': r['db']})

    # пары с MEL (все межпациентские)
    mel_pairs = cross[(cross['da'] == 'MEL') | (cross['db'] == 'MEL')]
    for _, r in mel_pairs.iterrows():
        decisions.append({'type': 'mel_pair_reported', 'a': r['a'], 'b': r['b'],
                          'distance': int(r['distance']), 'da': r['da'], 'db': r['db']})

    # --- 3. манифест (без исключённых) ---
    manifest = meta[~meta['img_id'].isin(exclude)].copy()
    manifest['filepath'] = manifest['img_id'].apply(lambda i: os.path.join('images', i))
    manifest['exclusion_reason'] = manifest['img_id'].map(exclude).fillna('')
    cols = ['img_id', 'filepath', 'patient_id', 'lesion_id', 'lesion_key', 'diagnostic',
            'category', 'biopsed', 'fitspatrick', 'age', 'gender', 'region',
            'exclusion_reason']
    manifest = manifest[cols]
    manifest['source'] = 'PAD-UFES-20 (Mendeley Data v1, CC BY 4.0)'

    # --- 4. фолды на связанных группах ---
    manifest['group'] = manifest['patient_id'].map(lambda p: uf.find(p))
    groups = manifest.groupby('group').agg(
        has_mel=('diagnostic', lambda s: int((s == 'MEL').any())),
        n_images=('img_id', 'count'),
        patients=('patient_id', 'nunique')).reset_index()

    from sklearn.model_selection import StratifiedGroupKFold
    n_mel_groups = int(groups['has_mel'].sum())
    folds = min(5, max(2, n_mel_groups))
    sgkf = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=42)
    fold_map = {}
    for fold, (_, valid_idx) in enumerate(sgkf.split(groups['group'], groups['has_mel'],
                                                     groups=groups['group'])):
        for g in groups.loc[valid_idx, 'group']:
            fold_map[g] = fold

    # --- 5. проверки ---
    checks = {}
    checks['excluded_not_in_manifest'] = int(manifest['img_id'].isin(exclude).sum()) == 0
    checks['no_duplicate_img_id'] = int(manifest['img_id'].duplicated().sum()) == 0
    # связанные группы не пересекают фолды
    manifest['fold'] = manifest['group'].map(fold_map)
    cross_fold_dup = 0
    for _, r in cross[cross['distance'] == 0].iterrows():
        a_group = uf.find(r['pa'])
        b_group = uf.find(r['pb'])
        if a_group == b_group and fold_map.get(a_group, -1) == fold_map.get(b_group, -1):
            pass
        else:
            cross_fold_dup += 1
    checks['linked_groups_same_fold'] = cross_fold_dup == 0
    checks['fold_coverage'] = int(manifest['fold'].isna().sum()) == 0

    # --- сохранение ---
    manifest.drop(columns=['group', 'fold']).to_csv(os.path.join(DATA, 'manifest.csv'), index=False)
    manifest[['patient_id', 'group', 'fold']].drop_duplicates().to_csv(
        os.path.join(DATA, 'patient_folds.csv'), index=False)
    pd.DataFrame([{'img_id': k, 'reason': v} for k, v in exclude.items()]).to_csv(
        os.path.join(DATA, 'exclusions.csv'), index=False)
    pd.DataFrame(decisions).to_csv(os.path.join(DATA, 'decisions.csv'), index=False)

    summary = {
        'total_images': int(len(meta)),
        'excluded_images': int(len(exclude)),
        'by_reason': {r: int(sum(1 for v in exclude.values() if v == r)) for r in sorted(set(exclude.values()))},
        'final_manifest_images': int(len(manifest)),
        'mel_images': int((manifest['diagnostic'] == 'MEL').sum()),
        'mel_lesions': int(manifest[manifest['diagnostic'] == 'MEL']['lesion_key'].nunique()),
        'mel_patients': int(manifest[manifest['diagnostic'] == 'MEL']['patient_id'].nunique()),
        'folds': folds,
        'mel_groups': n_mel_groups,
        'dhash0_linked_pairs': int(len(cross[cross['distance'] == 0])),
        'dhash1_2_candidates': int(len(cand12)),
        'mel_pairs_reported': int(len(mel_pairs)),
        'checks': checks,
    }
    with open(os.path.join(DATA, 'resolution_summary.json'), 'w', encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print('=' * 70)
    print('Разрешение дубликатов:')
    print('  исключено файлов:', len(exclude), summary['by_reason'])
    print('  итоговый манифест:', len(manifest), 'снимков')
    print('  MEL:', summary['mel_images'], 'снимков /', summary['mel_lesions'],
          'образований /', summary['mel_patients'], 'пациентов')
    print('  dHash=0 связанных пар:', summary['dhash0_linked_pairs'],
          '| кандидатов dHash 1-2:', summary['dhash1_2_candidates'],
          '| MEL-пар (все расстояния):', summary['mel_pairs_reported'])
    print('  фолдов:', folds, '| MEL-групп:', n_mel_groups)
    print('  проверки:', checks)
    print('Файлы обновлены в', DATA)


if __name__ == '__main__':
    main()
