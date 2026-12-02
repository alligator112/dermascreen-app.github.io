# -*- coding: utf-8 -*-
"""
Сверка BCN20000 с HAM10000 — финальная версия.

Запуск:  venv\\Scripts\\python.exe experiments/dermoscopy/bcn_crosscheck.py
Использует кеш data/bcn20000/hash_cache.pkl (если есть — повторный запуск быстрый).

Результаты в data/bcn20000/:
  bcn_candidates.csv      — кандидаты для обучения (6 однозначных классов)
  bcn_excluded.csv        — исключённые снимки с причиной
  bcn_suspicious_pairs.csv— спорные пары (внутренние дубли и кандидаты на визуальные дубли)
  crosscheck_summary.json — сводка
"""

import os
import json
import hashlib
import pickle
import numpy as np
import pandas as pd
from PIL import Image
from concurrent.futures import ProcessPoolExecutor

BASE = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
BCN_DIR = os.path.join(BASE, 'data', 'bcn20000')
BCN_META = os.path.join(BCN_DIR, 'bcn20000_metadata.csv')
BCN_IMG_DIR = os.path.join(BCN_DIR, 'images')
HAM_META = os.path.join(BASE, 'data', 'HAM10000_metadata.csv')
HAM_IMG_DIR = os.path.join(BASE, 'data', 'images')
CACHE = os.path.join(BCN_DIR, 'hash_cache.pkl')

NEAR_THRESHOLD = 3       # строгий порог dHash для «кандидатов на визуальные дубли»
HASH_SIZE = 8

CLASS_MAP = {'MEL': 'mel', 'NV': 'nv', 'BCC': 'bcc', 'BKL': 'bkl',
             'DF': 'df', 'VASC': 'vasc'}
SET_ASIDE = {'AK', 'SCC'}

POPCOUNT_16 = np.array([bin(i).count('1') for i in range(1 << 16)], dtype=np.uint8)


def sha256_of_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def dhash_of_file(path):
    img = Image.open(path).convert('L')
    img = img.resize((HASH_SIZE + 1, HASH_SIZE), Image.Resampling.LANCZOS)
    arr = np.asarray(img, dtype=np.uint8)
    bits = (arr[:, 1:] > arr[:, :-1]).flatten()
    h = 0
    for b in bits:
        h = (h << 1) | int(b)
    return int(h)


def hash_one(args):
    path, name = args
    return name, sha256_of_file(path), dhash_of_file(path)


def hash_all(paths, cache_key):
    if os.path.exists(CACHE):
        with open(CACHE, 'rb') as f:
            cache = pickle.load(f)
        if cache_key in cache:
            return cache[cache_key]
    out = {}
    with ProcessPoolExecutor(max_workers=8) as ex:
        for name, s, d in ex.map(hash_one, paths, chunksize=64):
            out[name] = (s, d)
    cache = {}
    if os.path.exists(CACHE):
        with open(CACHE, 'rb') as f:
            cache = pickle.load(f)
    cache[cache_key] = out
    with open(CACHE, 'wb') as f:
        pickle.dump(cache, f)
    return out


def popcount_vec(arr):
    arr = arr.astype(np.uint64)
    c = POPCOUNT_16[(arr & 0xFFFF).astype(np.int64)].astype(np.int64)
    c += POPCOUNT_16[((arr >> 16) & 0xFFFF).astype(np.int64)]
    c += POPCOUNT_16[((arr >> 32) & 0xFFFF).astype(np.int64)]
    c += POPCOUNT_16[((arr >> 48) & 0xFFFF).astype(np.int64)]
    return c


def main():
    print('Читаю метаданные...')
    bcn = pd.read_csv(BCN_META)
    ham = pd.read_csv(HAM_META)
    ham['filepath'] = ham['image_id'].apply(lambda i: os.path.join(HAM_IMG_DIR, i + '.jpg'))
    ham = ham[ham['filepath'].apply(os.path.exists)].reset_index(drop=True)

    bcn['image_path'] = bcn['bcn_filename'].apply(lambda f: os.path.join(BCN_IMG_DIR, f))
    bcn_missing = bcn[~bcn['image_path'].apply(os.path.exists)]
    bcn = bcn[bcn['image_path'].apply(os.path.exists)].reset_index(drop=True)

    print('Хеширую HAM10000 (%d)...' % len(ham))
    ham_paths = [(r['filepath'], r['image_id']) for _, r in ham.iterrows()]
    ham_hashes = hash_all(ham_paths, 'ham')

    print('Хеширую BCN20000 (%d)...' % len(bcn))
    bcn_paths = [(r['image_path'], r['bcn_filename']) for _, r in bcn.iterrows()]
    bcn_hashes = hash_all(bcn_paths, 'bcn')

    ham_dx = dict(zip(ham['image_id'], ham['dx']))
    bcn_info = {r['bcn_filename']: (r['lesion_id'], r['diagnosis'])
                for _, r in bcn.iterrows()}

    # --- точные дубли BCN <-> HAM ---
    ham_sha = {}
    for n, (s, d) in ham_hashes.items():
        ham_sha.setdefault(s, []).append(n)
    exact = [(n, hid) for n, (s, d) in bcn_hashes.items() for hid in ham_sha.get(s, [])]

    # --- внутренние дубли BCN (одинаковый SHA-256) ---
    sha_to_bcn = {}
    for n, (s, d) in bcn_hashes.items():
        sha_to_bcn.setdefault(s, []).append(n)
    internal_groups = {s: names for s, names in sha_to_bcn.items() if len(names) > 1}

    internal_keep, internal_extra, cross_dx_files = set(), set(), set()
    cross_dx_groups = []
    for s, names in internal_groups.items():
        names_sorted = sorted(names)
        dxs = {bcn_info[n][1] for n in names_sorted}
        if len(dxs) > 1:
            cross_dx_files.update(names_sorted)
            cross_dx_groups.append((s, names_sorted, sorted(dxs)))
        else:
            internal_keep.add(names_sorted[0])
            internal_extra.update(names_sorted[1:])

    # --- кандидаты на визуальные дубли (dHash <= порог) ---
    ham_names = list(ham_hashes.keys())
    ham_dhash_arr = np.array([ham_hashes[n][1] for n in ham_names], dtype=np.uint64)
    bcn_dhash = {n: d for n, (s, d) in bcn_hashes.items()}
    bcn_names = list(bcn_dhash.keys())

    near_rows = []
    chunk = 512
    for i in range(0, len(bcn_names), chunk):
        qchunk = bcn_names[i:i + chunk]
        qarr = np.array([bcn_dhash[n] for n in qchunk], dtype=np.uint64)
        xor = np.bitwise_xor(qarr[:, None], ham_dhash_arr[None, :])
        dist = popcount_vec(xor)
        rows, cols = np.where(dist <= NEAR_THRESHOLD)
        for r, c in zip(rows, cols):
            near_rows.append((qchunk[r], ham_names[c], int(dist[r, c])))
    near_rows.sort(key=lambda x: x[2])

    # --- кандидаты (6 классов) ---
    exclude_names = internal_extra | cross_dx_files | {n for n, _ in exact}
    candidates = bcn[(bcn['diagnosis'].isin(CLASS_MAP)) &
                     (~bcn['bcn_filename'].isin(exclude_names))].copy()
    near_names = {n for n, _, _ in near_rows}
    candidates['ham_dx'] = candidates['diagnosis'].map(CLASS_MAP)
    candidates['duplicate_status'] = candidates['bcn_filename'].apply(
        lambda f: 'near_duplicate_candidate' if f in near_names else 'clean')
    candidates['image_path'] = candidates['bcn_filename'].apply(
        lambda f: os.path.relpath(os.path.join(BCN_IMG_DIR, f), BASE))
    cols = ['image_path', 'bcn_filename', 'lesion_id', 'diagnosis', 'ham_dx', 'duplicate_status']
    candidates[cols].to_csv(os.path.join(BCN_DIR, 'bcn_candidates.csv'), index=False)

    # --- исключённые ---
    excluded_rows = []
    for _, r in bcn.iterrows():
        reason = None
        if r['bcn_filename'] in {n for n, _ in exact}:
            reason = 'exact_duplicate_ham10000'
        elif r['bcn_filename'] in cross_dx_files:
            reason = 'bcn_cross_diagnosis_duplicate'
        elif r['bcn_filename'] in internal_extra:
            reason = 'bcn_internal_duplicate'
        elif r['diagnosis'] in SET_ASIDE:
            reason = 'label_agreement_pending_%s' % r['diagnosis']
        if reason:
            excluded_rows.append({
                'image_path': os.path.relpath(r['image_path'], BASE),
                'bcn_filename': r['bcn_filename'],
                'lesion_id': r['lesion_id'],
                'diagnosis': r['diagnosis'],
                'reason': reason,
            })
    pd.DataFrame(excluded_rows).to_csv(os.path.join(BCN_DIR, 'bcn_excluded.csv'), index=False)

    # --- спорные пары ---
    susp = []
    for n, hid in exact:
        susp.append({'type': 'exact_ham', 'bcn_filename': n, 'other_id': hid,
                     'distance': 0, 'bcn_dx': bcn_info[n][1], 'other_dx': ham_dx[hid]})
    for s, names in internal_groups.items():
        for a, b in zip(sorted(names), sorted(names)[1:]):
            susp.append({'type': 'bcn_internal_exact', 'bcn_filename': a, 'other_id': b,
                         'distance': 0, 'bcn_dx': bcn_info[a][1], 'other_dx': bcn_info[b][1]})
    for n, hid, dist in near_rows:
        susp.append({'type': 'near_candidate', 'bcn_filename': n, 'other_id': hid,
                     'distance': dist, 'bcn_dx': bcn_info[n][1], 'other_dx': ham_dx[hid]})
    pd.DataFrame(susp).to_csv(os.path.join(BCN_DIR, 'bcn_suspicious_pairs.csv'), index=False)

    # --- сводка ---
    n_mel = int((candidates['diagnosis'] == 'MEL').sum())
    n_mel_les = int(candidates[candidates['diagnosis'] == 'MEL']['lesion_id'].nunique())
    summary = {
        'bcn_total_images': int(len(bcn)),
        'bcn_missing_files': int(len(bcn_missing)),
        'exact_duplicates_ham': int(len(exact)),
        'bcn_internal_duplicate_groups': len(internal_groups),
        'bcn_internal_duplicate_extra_files': int(len(internal_extra)),
        'bcn_cross_diagnosis_groups': len(cross_dx_groups),
        'bcn_cross_diagnosis_files': int(len(cross_dx_files)),
        'near_duplicate_threshold': NEAR_THRESHOLD,
        'near_duplicate_candidates': int(len(near_rows)),
        'candidates_images': int(len(candidates)),
        'candidates_lesions': int(candidates['lesion_id'].nunique()),
        'candidates_mel_images': n_mel,
        'candidates_mel_lesions': n_mel_les,
        'candidates_by_dx': {d: int((candidates['diagnosis'] == d).sum())
                             for d in CLASS_MAP},
        'class_map': CLASS_MAP,
        'set_aside': sorted(SET_ASIDE),
        'cross_diagnosis_groups_detail': [
            {'sha': s, 'files': names, 'dx': dxs} for s, names, dxs in cross_dx_groups],
    }
    with open(os.path.join(BCN_DIR, 'crosscheck_summary.json'), 'w', encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print('\n' + '=' * 60)
    print('РЕЗУЛЬТАТЫ СВЕРКИ')
    print('=' * 60)
    print('BCN снимков на диске:', len(bcn), '(нет файлов:', len(bcn_missing), ')')
    print('Точных дублей BCN<->HAM:', len(exact))
    print('Внутренних дублей BCN: групп', len(internal_groups),
          '| лишних файлов', len(internal_extra),
          '| кросс-диагноз групп', len(cross_dx_groups), '(', len(cross_dx_files), 'файлов)')
    print('Кандидатов визуальных дублей (dHash<=%d):' % NEAR_THRESHOLD, len(near_rows))
    print('Кандидатов для обучения:', len(candidates), 'снимков,',
          candidates['lesion_id'].nunique(), 'образований')
    print('  MEL:', n_mel, 'снимков,', n_mel_les, 'образований')
    print('  по классам:', summary['candidates_by_dx'])
    print('\nФайлы в', BCN_DIR)


if __name__ == '__main__':
    main()
