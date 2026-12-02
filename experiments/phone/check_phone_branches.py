# -*- coding: utf-8 -*-
"""
Короткая техническая проверка двух веток на CPU.

Проверяет: чтение батча, размерности выходов, формулу и потолок весов, кратность
образований, соответствие весов выходам, сохранение/загрузку тестового чекпойнта,
единый формат результатов, поведение сигнала и контракт подбора порогов.

Полное обучение не запускается. Всё пишется в отдельную папку tech_check.

Запуск:  venv\\Scripts\\python.exe experiments/phone/check_phone_branches.py
"""

import os
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras

import phone_branches as pb

BASE = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DATA = os.path.join(BASE, 'data', 'pad_ufes_20')
TEST_DIR = os.path.join(BASE, 'model', 'experiments', 'phone_carcinoma_v1', 'tech_check')
os.makedirs(TEST_DIR, exist_ok=True)
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')

ok = True


def check(name, cond, detail=''):
    global ok
    print(('PASS  ' if cond else 'FAIL  ') + name + (' :: ' + str(detail) if detail else ''))
    ok = ok and bool(cond)


def tiny_batch():
    manifest = pd.read_csv(os.path.join(DATA, 'manifest.csv'))
    folds = pd.read_csv(os.path.join(DATA, 'patient_folds.csv'))
    df = manifest.merge(folds[['patient_id', 'group', 'fold']], on='patient_id', how='left')
    df['path'] = df['img_id'].apply(lambda i: os.path.join(DATA, 'images', i))
    sub = pd.concat([g.sample(n=min(4, len(g)), random_state=42)
                     for _, g in df.groupby('diagnostic')]).reset_index(drop=True)
    # добавим второе фото к одному образованию, чтобы проверить кратность
    dup = sub.iloc[[0]].copy()
    dup['img_id'] = dup['img_id'].str.replace('.png', '_dup.png')
    if os.path.exists(os.path.join(DATA, 'images', sub.iloc[0]['img_id'])):
        dup['img_id'] = sub.iloc[0]['img_id']   # тот же файл, то же образование
    return pb.prepare_labels(pd.concat([sub, dup], ignore_index=True))


def synthetic(counts, lesions=None):
    """Синтетическая разметка: counts — {diagnostic: n}; lesions — сколько образований
    на диагноз (по умолчанию n). Возвращает prepare_labels-совместимый DataFrame."""
    rows = []
    k = 0
    for dx, n in counts.items():
        n_les = (lesions or {}).get(dx, n)
        for i in range(n):
            rows.append({'img_id': f'S{k:04d}.png', 'lesion_key': f'L{dx}{i % n_les}',
                         'patient_id': f'P{dx}{i % n_les}', 'diagnostic': dx})
            k += 1
    return pb.prepare_labels(pd.DataFrame(rows))


def expected_weights(part, k, target=None):
    """Независимый расчёт по описанию: класс clip(n/(k·n_класса),1,20) ÷ фото
    образования, среднее 1. target=None — по диагнозу (multiclass), иначе бинарная цель."""
    n = len(part)
    if target is None:
        counts = part['diagnostic'].value_counts()
        raw = np.array([min(max(n / (k * counts[dx]), 1.0), pb.WEIGHT_CAP) for dx in part['diagnostic']])
    else:
        pos = int(np.asarray(target).sum())
        neg = n - pos
        w_pos = min(max(n / (k * pos), 1.0), pb.WEIGHT_CAP) if pos else 1.0
        w_neg = min(max(n / (k * neg), 1.0), pb.WEIGHT_CAP) if neg else 1.0
        raw = np.where(np.asarray(target) > 0, w_pos, w_neg)
    les = part.groupby('lesion_key')['img_id'].transform('count').to_numpy(dtype=np.float64)
    w = raw / les
    return w / w.mean()


def main():
    tf.keras.utils.set_random_seed(pb.SEED)
    sub = tiny_batch()
    print('Техническая выборка:', len(sub), dict(sub['diagnostic'].value_counts()))

    # ---------- 1. форма и имена выходов ----------
    mc, _ = pb.build_model('multiclass')
    dh, _ = pb.build_model('dualhead')
    check('multiclass: один выход (None, 6)', mc.output_shape == (None, len(pb.DX_ORDER)), mc.output_shape)
    check('dualhead: два выхода (None,1)',
          len(dh.outputs) == 2 and all(o.shape == (None, 1) for o in dh.outputs),
          [o.shape for o in dh.outputs])
    check('dualhead: имена выходов mel_score/cancer_score',
          list(dh.output_names) == ['mel_score', 'cancer_score'], list(dh.output_names))

    # ---------- 1b. масштаб входа и разморозка fine-tune ----------
    rs = next((l for l in mc.layers if isinstance(l, keras.layers.Rescaling)), None)
    check('вход: Rescaling 1/127.5-1 стоит первым после входа',
          rs is not None and abs(float(rs.scale) - 1 / 127.5) < 1e-6
          and abs(float(rs.offset) + 1) < 1e-6)
    _, base = pb.build_model('multiclass')
    pb.set_finetune_trainable(base)
    names_tr = [l.name for l in base.layers if l.trainable]
    bn_tr = [l.name for l in base.layers
             if isinstance(l, keras.layers.BatchNormalization) and l.trainable]
    check('fine-tune: последний блок разморожен, BatchNorm заморожен',
          len(names_tr) > 0 and len(bn_tr) == 0, f'trainable={len(names_tr)}')
    check('fine-tune: ранние слои основы заморожены',
          base.layers[0].trainable is False and base.layers[1].trainable is False,
          [base.layers[0].name, base.layers[1].name])

    # ---------- 2. батчи ----------
    for task in pb.TASKS:
        ds = pb.make_dataset(sub, task, training=False, batch=8)
        xb, yb = next(iter(ds))
        check(f'{task}: батч картинок (8,224,224,3)', tuple(xb.shape) == (8, 224, 224, 3), xb.shape)
        check(f'{task}: dtype float32', xb.dtype == tf.float32, xb.dtype)
        check(f'{task}: пиксели 0..255 (нормализация внутри модели)',
              bool(tf.reduce_min(xb) >= 0 and tf.reduce_max(xb) <= 255))
        if task == 'multiclass':
            check('multiclass: метки (8,)', tuple(yb.shape) == (8,), yb.shape)
        else:
            check('dualhead: метки — кортеж двух выходов',
                  isinstance(yb, tuple) and len(yb) == 2)
        ds_w = pb.make_dataset(sub, task, training=False, batch=8, with_weights=True)
        batch_w = next(iter(ds_w))
        check(f'{task}: веса прикреплены третьим элементом', len(batch_w) == 3, len(batch_w))
        if task == 'dualhead':
            check('dualhead: веса — кортеж двух выходов',
                  isinstance(batch_w[2], tuple) and len(batch_w[2]) == 2)

    # ---------- 3. формула весов (независимый расчёт) ----------
    syn = synthetic({'MEL': 3, 'BCC': 10, 'SCC': 5, 'ACK': 10, 'NEV': 10, 'SEK': 10},
                    lesions={'MEL': 2})
    w = pb.sample_weights(syn, 'multiclass')
    check('multiclass: среднее весов ≈ 1', abs(float(w.mean()) - 1.0) < 1e-5, float(w.mean()))
    check('multiclass: совпадает с независимым расчётом',
          np.allclose(w, expected_weights(syn, len(pb.DX_ORDER)), atol=1e-5))
    mel_idx = syn.index[syn['diagnostic'] == 'MEL'].to_numpy()
    check('кратность: фото из образования с 2 снимками весит вдвое меньше',
          abs(w[mel_idx[0]] / w[mel_idx[1]] - 0.5) < 1e-4,
          f'{w[mel_idx[0]]:.4f} / {w[mel_idx[1]]:.4f}')
    dh_w = pb.sample_weights(syn, 'dualhead')
    check('dualhead: веса — кортеж из двух векторов',
          isinstance(dh_w, tuple) and len(dh_w) == 2)
    check('dualhead: mel веса совпадают с независимым расчётом',
          np.allclose(dh_w[0], expected_weights(syn, 2, syn['y_mel'].to_numpy()), atol=1e-5))
    check('dualhead: cancer веса совпадают с независимым расчётом',
          np.allclose(dh_w[1], expected_weights(syn, 2, syn['y_cancer'].to_numpy()), atol=1e-5))

    # потолок: 1 MEL из 271 дал бы 45 → должен быть 20
    syn_cap = synthetic({'MEL': 1, 'BCC': 30, 'SCC': 10, 'ACK': 30, 'NEV': 100, 'SEK': 100})
    w_cap = pb.sample_weights(syn_cap, 'multiclass')
    raw_mel = w_cap[syn_cap.index[syn_cap['diagnostic'] == 'MEL'][0]]
    raw_bcc = w_cap[syn_cap.index[syn_cap['diagnostic'] == 'BCC'][0]]
    check('потолок веса 20 применён (отношение MEL/BCC = 20 / 1.51)',
          abs(raw_mel / raw_bcc - pb.WEIGHT_CAP / (271 / (6 * 30))) < 0.02,
          f'{raw_mel / raw_bcc:.3f}')

    # ---------- 4. соответствие весов выходам (по именам) ----------
    model, _ = pb.build_model('dualhead')
    pb.compile_model(model, 'dualhead', 1e-2)
    mel_layer, can_layer = model.get_layer('mel_score'), model.get_layer('cancer_score')
    mel_before = [w.copy() for w in mel_layer.get_weights()]
    can_before = [w.copy() for w in can_layer.get_weights()]
    z = (np.zeros(len(sub), np.float32), np.ones(len(sub), np.float32))
    ds_z = pb.make_dataset(sub, 'dualhead', training=True, batch=8, with_weights=True, weights=z)
    model.fit(ds_z, epochs=1, steps_per_epoch=2, verbose=0)
    mel_same = all(np.allclose(a, b) for a, b in zip(mel_before, mel_layer.get_weights()))
    can_changed = not all(np.allclose(a, b) for a, b in zip(can_before, can_layer.get_weights()))
    check('веса привязаны к выходам по имени (mel=0 → голова MEL не меняется)',
          mel_same and can_changed, f'mel_unchanged={mel_same}, cancer_changed={can_changed}')

    # ---------- 5. обучение 1 шага, сохранение/загрузка ----------
    for task in pb.TASKS:
        model, _ = pb.build_model(task)
        pb.compile_model(model, task, pb.HEAD_LR)
        ds = pb.make_dataset(sub, task, training=True, batch=8, with_weights=True)
        model.fit(ds, epochs=1, steps_per_epoch=1, verbose=0)
        path = os.path.join(TEST_DIR, f'{task}_tech.keras')
        model.save(path)
        loaded = keras.models.load_model(path)
        check(f'{task}: чекпойнт сохраняется и загружается с теми же весами',
              all(np.allclose(a, b, atol=1e-6) for a, b in zip(model.get_weights(), loaded.get_weights())))
        mel, cancer = pb.scores_for(model, sub, task)
        mel2, cancer2 = pb.scores_for(loaded, sub, task)
        check(f'{task}: баллы после загрузки совпадают',
              np.allclose(mel, mel2, atol=1e-6) and np.allclose(cancer, cancer2, atol=1e-6))
        check(f'{task}: баллы в [0,1]',
              bool((mel >= 0).all() and (mel <= 1).all() and (cancer >= 0).all() and (cancer <= 1).all()))
        if task == 'multiclass':
            check('multiclass: p(MEL)+p(BCC)+p(SCC) <= 1', bool(((mel + cancer) <= 1 + 1e-6).all()),
                  float((mel + cancer).max()))

    # ---------- 6. единый формат ----------
    model, _ = pb.build_model('multiclass')
    mel, cancer = pb.scores_for(model, sub, 'multiclass')
    res = pb.format_results(sub, mel, cancer, variant='multiclass', split='test')
    check('формат: колонки соответствуют контракту', list(res.columns) == pb.RESULTS_COLUMNS, list(res.columns))
    check('формат: строк столько же, сколько снимков', len(res) == len(sub), len(res))
    check('формат: идентификаторы сохранены',
          bool((res['img_id'].values == sub['img_id'].values).all())
          and bool((res['lesion_key'].values == sub['lesion_key'].values).all())
          and bool((res['group'].values == sub['group'].values).all()))

    # ---------- 7. сигнал и метрики ----------
    d = res.copy()
    d.loc[0, ['mel_score', 'cancer_score']] = [0.9, 0.1]
    d.loc[1, ['mel_score', 'cancer_score']] = [0.1, 0.9]
    d.loc[2, ['mel_score', 'cancer_score']] = [0.7, 0.7]
    s = pb.add_signal(d, 0.6, 0.6)
    check('сигнал: mel>=t1 срабатывает', bool(s.loc[0, 'signal']) and bool(s.loc[0, 'mel_hit']))
    check('сигнал: cancer>=t2 срабатывает', bool(s.loc[1, 'signal']) and bool(s.loc[1, 'cancer_hit']))
    check('сигнал: двойное срабатывание на одном снимке', bool(s.loc[2, 'mel_hit'] and s.loc[2, 'cancer_hit']))
    ev = pb.evaluate(d, 0.6, 0.6)
    check('метрики: FP на доброкачественных считается один раз',
          ev['double_hit_benign'] <= ev['benign']['fp'],
          f"двойных {ev['double_hit_benign']}, FP {ev['benign']['fp']}")
    check('метрики: точная граница включена (>=)',
          bool(pb.add_signal(pd.DataFrame({'mel_score': [0.6], 'cancer_score': [0.0]}),
                             0.6, 0.6)['signal'].iloc[0]))
    les_ev = pb.evaluate_by_lesion(d, 0.6, 0.6)
    check('метрики по образованиям: сумма диагнозов = число образований',
          sum(v['n'] for v in les_ev['per_diagnosis'].values()) == d['lesion_key'].nunique())

    # ---------- 8. совместный подбор порогов (реализовано на этапе 2) ----------
    r = pb.select_two_thresholds(mel, cancer, sub['diagnostic'].to_numpy(),
                                 sub['diagnostic'].isin(['NEV', 'SEK']).to_numpy())
    check('select_two_thresholds: возвращает допустимую пару',
          r['valid'] and r['fp_benign'] <= r['fp_limit'])
    check('select_two_thresholds: раздельные счётчики BCC и SCC',
          'bcc_found' in r and 'scc_found' in r and r['bcc_total'] + r['scc_total'] ==
          int(sub['diagnostic'].isin(['BCC', 'SCC']).sum()))

    print('\nИТОГ:', 'ALL PASS' if ok else 'ЕСТЬ ОШИБКИ')
    raise SystemExit(0 if ok else 1)


if __name__ == '__main__':
    main()
