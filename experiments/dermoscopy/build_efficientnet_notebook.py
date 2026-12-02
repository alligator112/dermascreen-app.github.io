# -*- coding: utf-8 -*-
"""
Генератор Colab-ноутбука для двух веток EfficientNetV2-S (полное обучение на T4).

Запуск:  venv\\Scripts\\python.exe experiments/dermoscopy/build_efficientnet_notebook.py
Создаёт DermaScreen_EfficientNet_Colab.ipynb.

Ноутбук: проверяет разбиение, скачивает HAM10000, обучает ветви A (бинарная) и B
(7 классов softmax, общий балл = p(mel)+p(bcc)+p(akiec)) с одинаковым протоколом,
выбирает чекпойнт по критерию на валидации и сравнивает с воспроизведённой MEL 4.
"""

import argparse
import base64
import gzip
import json
from pathlib import Path
from textwrap import dedent

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
V2 = ROOT / 'model' / 'experiments' / 'ham10000_grouped_v2'
MEL = ROOT / 'model' / 'experiments' / 'mel_reduce_misses' / '20261127T045257Z'
NOTEBOOK = HERE / 'DermaScreen_EfficientNet_Colab.ipynb'
COMMON = HERE / 'efficientnet_common.py'

summary = json.loads((V2 / 'summary.json').read_text(encoding='utf-8'))


def build_notebook(recovery=False, kaggle=False):
    cells = []

    def markdown(s):
        cells.append({'cell_type': 'markdown', 'metadata': {}, 'source': dedent(s).strip()})

    def code(s):
        s = dedent(s).strip() + '\n'
        if kaggle:
            s = s.replace("'/content", "'/kaggle/working")
            s = s.replace("if not any('T4' in name.upper() for name in gpu_names):",
                          'if not gpus:')
            s = s.replace('Выберите NVIDIA T4', 'Выберите GPU в Kaggle')
            s = s.replace('from google.colab import files\n', '').replace('files.download(bundle)\n', '')
        compile(s, '<colab cell>', 'exec')
        cells.append({'cell_type': 'code', 'metadata': {}, 'source': s,
                      'execution_count': None, 'outputs': []})

    markdown("""
        # ДермаСкрин — две ветки EfficientNetV2-S на HAM10000

        - **Ветвь A** — один общий бинарный выход (положительная группа mel+bcc+akiec).
        - **Ветвь B** — семь диагнозов softmax; общий балл = p(mel)+p(bcc)+p(akiec).

        Вход обеих веток: RGB 300×300, float32 0–255 (нормализация встроена через
        `include_preprocessing=True`). Одинаковые веса основы, аугментация, порядок,
        оптимизатор, этапы и веса снимков (MEL=4, BCC=2, AKIEC=2, прочие=1).

        Этапы: 3 эпохи головы (основа заморожена, LR=1e-3) + 8 эпох дообучения
        последнего блока `block6o`+`top` (LR=1e-5), BatchNorm в инференсе. Чекпойнт
        выбирается по итогам каждой эпохи по критерию валидации.

        Выберите GPU (T4) и выполните ячейки по порядку.
    """)

    if kaggle:
        markdown("""
            В Kaggle выберите GPU и включите Internet для официальных весов ImageNet
            и закреплённой версии HAM10000. Для сохранения результатов запустите
            Save Version → Save & Run All. ZIP окажется в Output.
        """)

    code("""
        import base64, gzip, hashlib, io, json, shutil, sys
        from datetime import datetime, timezone
        from pathlib import Path

        import numpy as np
        import pandas as pd
        import tensorflow as tf
        from tensorflow import keras

        SEED = 42
        SEED2 = 2026
        IMG = (300, 300)
        BATCH = 32
        HEAD_EPOCHS = 3
        HEAD_LR = 1e-3
        FINE_EPOCHS = 8
        FINE_LR = 1e-5
        FP_LIMIT = 79
        BCC_AKIEC_MIN = 70
        CLASSES = ['mel', 'bcc', 'akiec', 'nv', 'bkl', 'df', 'vasc']
        CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}
        HIGH_CODES = {'mel', 'bcc', 'akiec'}
        WEIGHTS = {'mel': 4.0, 'bcc': 2.0, 'akiec': 2.0, 'nv': 1.0, 'bkl': 1.0, 'df': 1.0, 'vasc': 1.0}
        DATA_DIR = Path('/content/ham10000')
        RUN_ID = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
        OUT = Path('/content') / f'efficientnet-ham-{RUN_ID}'

        def require(cond, msg):
            if not cond:
                raise ValueError(msg)

        tf.keras.utils.set_random_seed(SEED)
        gpus = tf.config.list_physical_devices('GPU')
        print('TF', tf.__version__, '| Keras', keras.__version__, '| GPU:', len(gpus))
        gpu_names = [tf.config.experimental.get_device_details(gpu).get('device_name', '') for gpu in gpus]
        print('Устройства GPU:', gpu_names)
        if not any('T4' in name.upper() for name in gpu_names):
            raise RuntimeError('Выберите NVIDIA T4 и повторно запустите ячейки.')
        OUT.mkdir(parents=True, exist_ok=True)
    """)

    if recovery:
        code("""
            for gpu in gpus:
                tf.config.experimental.set_memory_growth(gpu, True)
            keras.mixed_precision.set_global_policy('mixed_float16')
            print('Повторный запуск с mixed_float16. Выходы модели остаются float32.')
        """)

    files = {n: (V2 / f'{n}.csv').read_bytes() for n in ('train', 'val', 'test')}
    embedded = {n: base64.b64encode(gzip.compress(d, mtime=0)).decode() for n, d in files.items()}
    mel_scores = pd.read_csv(MEL / 'val_scores.csv')[['image_id', 'experiment']]
    mel_scores_json = mel_scores.set_index('image_id')['experiment'].to_dict()

    code(
        'SPLIT_SUMMARY = ' + repr(summary) + '\n' +
        'COMPRESSED_CSV = ' + repr(embedded) + '\n' +
        'MEL4_VAL_SCORES = ' + repr(mel_scores_json) + '\n' +
        dedent("""
            parts = {}
            for name, encoded in COMPRESSED_CSV.items():
                data = gzip.decompress(base64.b64decode(encoded))
                require(hashlib.sha256(data).hexdigest() == SPLIT_SUMMARY['sha256'][name],
                        f'Контрольная сумма {name}.csv')
                parts[name] = pd.read_csv(io.BytesIO(data))
                (OUT / f'{name}.csv').write_bytes(data)
            combined = pd.concat([p.assign(split=n) for n, p in parts.items()], ignore_index=True)
            require(len(combined) == 10015 and combined.image_id.is_unique, 'Разбиение 10015')
            for col in ('image_id', 'lesion_id', 'group_id'):
                require(combined.groupby(col).split.nunique().max() == 1, f'Пересечение {col}')
            for name, part in parts.items():
                require((part.label == part.dx.isin(HIGH_CODES).astype(int)).all(), f'Метки {name}')
                print(name, len(part), part.lesion_id.nunique())
        """)
    )

    code("""
        def available_images():
            return {
                photo.stem: str(photo)
                for folder in ('images', 'HAM10000_images_part_1', 'HAM10000_images_part_2')
                for photo in (DATA_DIR / folder).glob('ISIC_*.jpg')
            }

        paths = available_images()
        if not set(combined.image_id).issubset(paths):
            from importlib.util import find_spec
            from subprocess import check_call
            if find_spec('huggingface_hub') is None:
                check_call([sys.executable, '-m', 'pip', 'install', '-q', 'huggingface_hub'])
            from huggingface_hub import snapshot_download
            print('Скачиваю публичную версию HAM10000...')
            snapshot_download(
                repo_id=SPLIT_SUMMARY['dataset_mirror'], repo_type='dataset',
                revision=SPLIT_SUMMARY['dataset_revision'], local_dir=DATA_DIR,
                allow_patterns=['HAM10000_images_part_1/*.jpg', 'HAM10000_images_part_2/*.jpg',
                                'HAM10000_metadata.csv'], max_workers=12)
            paths = available_images()

        for name, part in parts.items():
            part['path'] = part.image_id.map(paths)
            require(part.path.notna().all(), f'Нет изображений {name}')
        print('Изображения готовы.')
    """)

    common_src = COMMON.read_text(encoding='utf-8')
    if recovery:
        common_src = common_src.replace("activation='sigmoid', name=", "activation='sigmoid', dtype='float32', name=")
        common_src = common_src.replace("activation='softmax', name=", "activation='softmax', dtype='float32', name=")
    code(common_src)

    code("""
        def make_parts(part):
            bin_lab = part['label'].to_numpy().astype(np.float32)
            cls_lab = part['dx'].map(CLASS_TO_IDX).to_numpy()
            w = part['dx'].map(WEIGHTS).to_numpy().astype(np.float32)
            return bin_lab, cls_lab, w

        tr_bin, tr_cls, tr_w = make_parts(parts['train'])
        va_bin, va_cls, va_w = make_parts(parts['val'])

        train_dsA = make_dataset(parts['train'], tr_bin, tr_w, training=True, seed=SEED)
        train_dsB = make_dataset(parts['train'], tr_cls, tr_w, training=True, seed=SEED)
        val_dsA = make_dataset(parts['val'], va_bin, va_w, training=False)
        val_dsB = make_dataset(parts['val'], va_cls, va_w, training=False)
        print('Датасеты готовы.')
    """)

    code("""
        baseA = build_base()
        modelA = build_branch_a(baseA)
        baseB = build_base()
        modelB = build_branch_b(baseB)
        weight_check_a = make_dataset(parts['train'].iloc[:BATCH], tr_bin[:BATCH], tr_w[:BATCH])
        weight_check_b = make_dataset(parts['train'].iloc[:BATCH], tr_cls[:BATCH], tr_w[:BATCH])
        require(verify_weight_once(modelA, weight_check_a, 'binary_crossentropy'), 'Вес A')
        require(verify_weight_once(modelB, weight_check_b, 'sparse_categorical_crossentropy'), 'Вес B')
        print('Модели собраны, вес применяется один раз.')

        def val_score(model, val_ds, is_binary):
            if is_binary:
                p = model.predict(val_ds, verbose=0).ravel()
            else:
                prob = model.predict(val_ds, verbose=0)
                p = prob[:, 0] + prob[:, 1] + prob[:, 2]  # p(mel)+p(bcc)+p(akiec)
            r = select_threshold(p, parts['val']['dx'], parts['val']['label'])
            return p, r

        def train_and_select(model, base, train_ds, val_ds, is_binary, loss, name):
            best = None  # (sort_key, epoch, weights, score)
            base.trainable = False
            model.compile(optimizer=keras.optimizers.Adam(HEAD_LR), loss=loss)
            epoch = 0
            history = []
            for e in range(HEAD_EPOCHS):
                h = model.fit(train_ds, epochs=1, verbose=2)
                epoch += 1
                p, r = val_score(model, val_ds, is_binary)
                history.append(('head', epoch, r))
                if r is not None:
                    t, mel, fp, bccak = r
                    key = (mel, -fp, bccak, -epoch)  # раньше эпоха при равенстве
                    if best is None or key > best[0]:
                        best = (key, epoch, model.get_weights(), r)
            set_finetune_trainable(base)
            model.compile(optimizer=keras.optimizers.Adam(FINE_LR), loss=loss)
            for e in range(FINE_EPOCHS):
                model.fit(train_ds, epochs=1, verbose=2)
                epoch += 1
                p, r = val_score(model, val_ds, is_binary)
                history.append(('fine', epoch, r))
                if r is not None:
                    t, mel, fp, bccak = r
                    key = (mel, -fp, bccak, -epoch)
                    if best is None or key > best[0]:
                        best = (key, epoch, model.get_weights(), r)
            if best is not None:
                model.set_weights(best[2])
            print(name, 'лучшая эпоха:', best[1] if best else None,
                  '| результат:', best[3] if best else None)
            return model, best, history
    """)

    code("""
        modelA, bestA, histA = train_and_select(modelA, baseA, train_dsA, val_dsA,
                                                True, 'binary_crossentropy', 'A')
        modelA.save(OUT / 'branch_a.keras')
        pA, rA = val_score(modelA, val_dsA, True)
    """)

    code("""
        modelB, bestB, histB = train_and_select(modelB, baseB, train_dsB, val_dsB,
                                                False, 'sparse_categorical_crossentropy', 'B')
        modelB.save(OUT / 'branch_b.keras')
        probB = modelB.predict(val_dsB, verbose=0)
        pB = probB[:, 0] + probB[:, 1] + probB[:, 2]
        rB = select_threshold(pB, parts['val']['dx'], parts['val']['label'])
    """)

    code("""
        val = parts['val']
        p_mel4 = val['image_id'].map(MEL4_VAL_SCORES).to_numpy()
        r_mel4 = select_threshold(p_mel4, val['dx'], val['label'])

        def row(name, p, r):
            if r is None:
                return {'name': name, 'passed': False, 'reason': 'нет порога в ограничениях'}
            t, mel, fp, bccak = r
            is_neg = (val['label'] == 0).to_numpy()
            is_mel = (val['dx'] == 'mel').to_numpy()
            is_bcc = (val['dx'] == 'bcc').to_numpy()
            is_akiec = (val['dx'] == 'akiec').to_numpy()
            m = p >= t
            return {'name': name, 'passed': True, 'threshold': float(t),
                    'mel_found': int(mel), 'mel_missed': int(is_mel.sum()) - int(mel),
                    'fp': int(fp), 'bcc_found': int((m & is_bcc).sum()),
                    'akiec_found': int((m & is_akiec).sum()),
                    'bcc_akiec': int(bccak)}

        rows = {'mel4': row('MEL 4', p_mel4, r_mel4),
                'branch_a': row('ветвь A', pA, rA),
                'branch_b': row('ветвь B', pB, rB)}
        print(json.dumps(rows, ensure_ascii=False, indent=2))

        # цель: +5 MEL относительно MEL 4 при одинаковых ограничениях
        goal_ok = False
        best_new = None
        for k in ('branch_a', 'branch_b'):
            if rows[k]['passed']:
                d = rows[k]
                if best_new is None or d['mel_found'] > best_new['mel_found']:
                    best_new = d
        if best_new is not None and rows['mel4']['passed']:
            gain = best_new['mel_found'] - rows['mel4']['mel_found']
            goal_ok = gain >= 5
            print('Прирост MEL у лучшей новой ветки относительно MEL 4:', gain)
        else:
            gain = None
        print('Цель (+5 MEL) достигнута:', bool(goal_ok))
    """)

    code("""
        # Таблица ошибок по 7 диагнозам + парные изменения по image_id
        def fired_mask(p, r):
            return p >= r[0] if r is not None else None

        m_mel4 = fired_mask(p_mel4, r_mel4)
        m_A = fired_mask(pA, rA)
        m_B = fired_mask(pB, rB)

        diag = []
        for dx_name in CLASSES:
            subset = val['dx'].to_numpy() == dx_name
            record = {'dx': dx_name, 'n': int(subset.sum())}
            for label, mask in [('mel4', m_mel4), ('A', m_A), ('B', m_B)]:
                record[f'{label}_fired'] = int((mask & subset).sum()) if mask is not None else None
            diag.append(record)
        print('Таблица срабатываний по диагнозам (MEL4 / A / B):')
        for d in diag:
            print(d)

        # парные изменения A vs MEL4 и B vs MEL4
        for label, mnew in [('A', m_A), ('B', m_B)]:
            if mnew is None or m_mel4 is None:
                continue
            different = mnew != m_mel4
            changed = val.loc[different, ['image_id', 'dx', 'label']].copy()
            changed['change'] = np.where(mnew[different], 'gained', 'lost')
            changed.to_csv(OUT / f'pairwise_{label}_vs_mel4.csv', index=False)

        pd.DataFrame(diag).to_csv(OUT / 'diagnosis_table.csv', index=False)
    """)

    code("""
        # Сохранение артефактов
        val_out = val[['image_id', 'dx', 'label']].copy()
        val_out['mel4_score'] = p_mel4
        val_out['branch_a_score'] = pA
        val_out['branch_b_overall'] = pB
        for i, c in enumerate(CLASSES):
            val_out['branch_b_p_%s' % c] = probB[:, i]
        val_out.to_csv(OUT / 'val_scores.csv', index=False)

        manifest = {
            'run_id': RUN_ID, 'seed': SEED, 'seed2': SEED2,
            'img': list(IMG), 'batch': BATCH,
            'head_epochs': HEAD_EPOCHS, 'head_lr': HEAD_LR,
            'fine_epochs': FINE_EPOCHS, 'fine_lr': FINE_LR,
            'class_map': CLASSES, 'class_to_idx': CLASS_TO_IDX,
            'weights': WEIGHTS, 'high_codes': sorted(HIGH_CODES),
            'preprocess': 'rgb 300x300 bilinear, 0-255, include_preprocessing=True',
            'trainable_finetune': 'block6o_* и top_* кроме BatchNormalization',
            'fp_limit': FP_LIMIT, 'bcc_akiec_min': BCC_AKIEC_MIN,
            'threshold_method': 'score>=threshold; max MEL при FP<=79 и BCC+AKIEC>=70; '
                                'равенство: меньше FP, больше BCC+AKIEC, выше порог; '
                                'равные баллы одним блоком',
            'split_sha256': SPLIT_SUMMARY['sha256'],
            'gpu_names': gpu_names,
            'versions': {'tensorflow': tf.__version__, 'keras': keras.__version__},
            'precision_policy': keras.mixed_precision.global_policy().name,
            'validation_gain_mel': gain,
            'validation_goal_met': goal_ok,
            'checkpoint_sha256': {
                'branch_a': hashlib.sha256((OUT / 'branch_a.keras').read_bytes()).hexdigest(),
                'branch_b': hashlib.sha256((OUT / 'branch_b.keras').read_bytes()).hexdigest(),
            },
            'rows': rows,
            'histories': {'A': histA, 'B': histB},
        }
        (OUT / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    """)

    code("""
        # Independent split, evaluated after metadata and weights are saved.
        from google.colab import files
        test_frame = parts['test']
        eval_bin, eval_cls, eval_w = make_parts(test_frame)
        test_a = make_dataset(test_frame, eval_bin, eval_w)
        test_b = make_dataset(test_frame, eval_cls, eval_w)
        test_out = test_frame[['image_id', 'dx', 'label']].copy()
        operating_points = {}
        for key, model, dataset, val_predictions in (
                ('branch_a', modelA, test_a, pA), ('branch_b', modelB, test_b, pB)):
            fixed = rows[key].get('threshold')
            if fixed is None:
                relaxed = select_threshold(val_predictions, val.dx, val.label, bcc_akiec_min=0)
                if relaxed is None:
                    print(key, 'нет валидационного порога даже при одном лимите FP')
                    continue
                fixed = float(relaxed[0])
            values = model.predict(dataset, verbose=0)
            score = values[:, 0] if key == 'branch_a' else values[:, 0] + values[:, 1] + values[:, 2]
            flags = score.astype(np.float64) >= fixed
            test_out[f'{key}_score'] = score
            test_out[f'{key}_fired'] = flags
            operating_points[key] = {
                'threshold_from_validation': fixed, 'strict_validation': rows[key]['passed'],
                'mel_missed': int((test_frame.dx.eq('mel') & ~flags).sum()),
                'false_signals': int((test_frame.label.eq(0) & flags).sum()),
            }
        test_out.to_csv(OUT / 'test_scores_colab.csv', index=False)
        (OUT / 'test_metrics_colab.json').write_text(json.dumps(operating_points, indent=2), encoding='utf-8')
        print('Контрольный тест HAM:', json.dumps(operating_points, ensure_ascii=False))
        bundle = shutil.make_archive(str(OUT), 'zip', root_dir=OUT)
        print('Архив:', bundle)
        files.download(bundle)
    """)

    metadata = {
        'colab': {'provenance': [], 'gpuType': 'T4'},
        'accelerator': 'GPU',
        'kernelspec': {'name': 'python3', 'display_name': 'Python 3'},
        'language_info': {'name': 'python'},
    }
    if kaggle:
        destination = HERE / 'DermaScreen_EfficientNet_Kaggle.ipynb'
    else:
        destination = NOTEBOOK.with_stem(f'{NOTEBOOK.stem}_Recovery') if recovery else NOTEBOOK
    destination.write_text(json.dumps(
        dict(cells=cells, metadata=metadata, nbformat=4, nbformat_minor=0),
        ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
    print('Notebook:', destination.name, destination.stat().st_size, 'bytes')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    variants = parser.add_mutually_exclusive_group()
    variants.add_argument('--recovery', action='store_true', help='Use T4 mixed precision in a separate notebook')
    variants.add_argument('--kaggle', action='store_true', help='Save an executable Kaggle notebook')
    options = parser.parse_args()
    build_notebook(recovery=options.recovery or options.kaggle, kaggle=options.kaggle)
