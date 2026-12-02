# -*- coding: utf-8 -*-
"""
Генератор Colab-ноутбука для эксперимента с фото с телефона (PAD-UFES-20), v2.

Запуск:  venv\\Scripts\\python.exe experiments/phone/build_phone_notebook.py
"""

import base64
import gzip
import json
from pathlib import Path
from textwrap import dedent

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA = ROOT / 'data' / 'pad_ufes_20'
NOTEBOOK = HERE / 'DermaScreen_Phone_Colab.ipynb'
COMMON = HERE / 'phone_common.py'


def build_notebook():
    cells = []

    def markdown(s):
        cells.append({'cell_type': 'markdown', 'metadata': {}, 'source': dedent(s).strip()})

    def code(s):
        s = dedent(s).strip() + '\n'
        compile(s, '<colab cell>', 'exec')
        cells.append({'cell_type': 'code', 'metadata': {}, 'source': s,
                      'execution_count': None, 'outputs': []})

    markdown("""
        # ДермаСкрин — обычные фото с телефона (PAD-UFES-20), v2

        Лёгкая MobileNetV2 (вход — только изображение, RGB 224×224, PNG), бинарная
        метка «меланома» (MEL=1, прочие=0). BCC/SCC — другие раки, ACK — предрак;
        они не считаются доброкачественными.

        - 5-фолдовая групповая CV по пациентам. В каждом фолде порог выбирается на
          внутренней валидации из обучающей части, проверка — на отложенном фолде.
        - Чекпойнт (веса + оптимизатор) после каждой эпохи на Google Drive; повторный
          запуск возобновляется с последнего чекпойнта.
        - Сравнение с MEL 4 (фиксированный порог) на тех же строках.

        Выберите GPU (T4). На Drive положите `dermascreen_phone/skin_model_experiment.keras`.
        При отсутствии папки `images` ноутбук скачает официальный архив PAD-UFES-20
        и распакует снимки из зафиксированного манифеста на диск Colab.
    """)

    code("""
        import base64, gzip, hashlib, io, json, os, shutil, subprocess, tempfile, zipfile
        from pathlib import Path

        import numpy as np
        import pandas as pd
        import tensorflow as tf
        from tensorflow import keras
        from sklearn.model_selection import train_test_split

        SEED = 42
        IMG = (224, 224)
        BATCH = 32
        HEAD_EPOCHS = 10
        HEAD_LR = 1e-3
        FINE_EPOCHS = 5
        FINE_LR = 1e-5
        MEL_WEIGHT = 20.0
        FP_FRAC = 0.10          # критерий: <=10% ложных сигналов на доброкачественных
        MEL4_THRESHOLD = 0.6230511665344238

        from google.colab import drive
        drive.mount('/content/drive')
        ROOT = Path('/content/drive/MyDrive/dermascreen_phone')
        CKPT = ROOT / 'phone_cv_v3' / 'checkpoints'
        CKPT.mkdir(parents=True, exist_ok=True)
        OUT = ROOT / 'phone_cv_v3' / 'run_output'
        OUT.mkdir(parents=True, exist_ok=True)

        tf.keras.utils.set_random_seed(SEED)
        gpus = tf.config.list_physical_devices('GPU')
        print('TF', tf.__version__, '| Keras', keras.__version__, '| GPU:', len(gpus))
        if not gpus:
            raise RuntimeError('Выберите GPU и повторно запустите ячейки.')
    """)

    manifest_bytes = (DATA / 'manifest.csv').read_bytes()
    folds_bytes = (DATA / 'patient_folds.csv').read_bytes()
    embedded = {
        'manifest.csv': base64.b64encode(gzip.compress(manifest_bytes, mtime=0)).decode(),
        'patient_folds.csv': base64.b64encode(gzip.compress(folds_bytes, mtime=0)).decode(),
    }

    code(
        'COMPRESSED = ' + repr(embedded) + '\n' +
        dedent("""
            def load_csv(name):
                return gzip.decompress(base64.b64decode(COMPRESSED[name])).decode()

            manifest = pd.read_csv(io.StringIO(load_csv('manifest.csv')))
            pf = pd.read_csv(io.StringIO(load_csv('patient_folds.csv')))
            manifest = manifest.merge(pf[['patient_id', 'group', 'fold']], on='patient_id',
                                      how='left', validate='many_to_one')
            if (manifest[['group', 'fold']].isna().any().any()
                    or manifest['img_id'].duplicated().any()
                    or manifest.groupby('group')['fold'].nunique().max() != 1
                    or manifest.groupby('lesion_key')['fold'].nunique().max() != 1):
                raise ValueError('Разбиение не покрывает манифест или группы пересекают фолды.')
            print('Манифест:', len(manifest), 'снимков | фолдов:', int(manifest['fold'].max()) + 1)
            print(manifest['diagnostic'].value_counts().to_string())
        """)
    )

    code("""
        IMAGES = ROOT / 'images'
        if not IMAGES.exists():
            IMAGES = Path('/content/pad_ufes_20')
            IMAGES.mkdir(exist_ok=True)
            needed = set(manifest['img_id']) - {p.name for p in IMAGES.glob('*.png')}
            if needed:
                archive = Path('/content/pad_ufes_20_v1.zip')
                url = 'https://data.mendeley.com/public-api/zip/zr7vgbcyr2/download/1'
                if not archive.exists():
                    part = archive.with_suffix('.partial')
                    subprocess.run(['curl', '--fail', '--location', '--retry', '3',
                                    '--continue-at', '-', '--output', str(part), url], check=True)
                    part.replace(archive)
                with archive.open('rb') as f:
                    sha = hashlib.file_digest(f, 'sha256').hexdigest()
                if sha != 'e8c7e17bac1698c97e44d4096ec20ac1b91c135285c1446b7b2e7ebbc9be933c':
                    raise RuntimeError('Контрольная сумма PAD-UFES-20 не совпала.')
                with zipfile.ZipFile(archive) as outer, tempfile.TemporaryDirectory(dir='/content') as tmp:
                    subarchive = Path(tmp) / 'part.zip'
                    for index in (1, 2, 3):
                        with outer.open(f'images/imgs_part_{index}.zip') as src, subarchive.open('wb') as dst:
                            shutil.copyfileobj(src, dst)
                        with zipfile.ZipFile(subarchive) as inner:
                            for name in inner.namelist():
                                basename = Path(name).name
                                if basename in needed:
                                    partial = IMAGES / f'{basename}.partial'
                                    with inner.open(name) as src, partial.open('wb') as dst:
                                        shutil.copyfileobj(src, dst)
                                    partial.replace(IMAGES / basename)
                                    needed.remove(basename)
        manifest['path'] = manifest['img_id'].apply(lambda i: str(IMAGES / i))
        missing = manifest[~manifest['path'].apply(os.path.exists)]
        print('Отсутствует файлов:', len(missing))
        if len(missing):
            raise RuntimeError('Отсутствуют файлы из манифеста: ' + str(len(missing)) +
                               '. Ошибка подготовки не должна менять состав теста.')
        manifest['is_mel'] = (manifest['diagnostic'] == 'MEL').astype(int)
        manifest['is_benign'] = manifest['diagnostic'].isin(['NEV', 'SEK'])
        manifest['is_skin_cancer'] = manifest['diagnostic'].isin(['BCC', 'SCC'])
        print('Доступно снимков:', len(manifest))
    """)

    common_src = COMMON.read_text(encoding='utf-8')
    code(common_src)

    code("""
        # --- MEL 4 (ориентир) ---
        MEL4_PATH = ROOT / 'skin_model_experiment.keras'
        if not MEL4_PATH.exists():
            from google.colab import files
            uploads = files.upload()
            payload = uploads.get(MEL4_PATH.name)
            if payload is None or hashlib.sha256(payload).hexdigest() != 'ba616bdf4b19ca4c90c91b2420abf54909f485e3f8ba637d4d4adc8b82eeafdb':
                raise ValueError('Загрузите проверенный файл весов MEL 4.')
            MEL4_PATH.write_bytes(payload)
        with MEL4_PATH.open('rb') as f:
            if hashlib.file_digest(f, 'sha256').hexdigest() != 'ba616bdf4b19ca4c90c91b2420abf54909f485e3f8ba637d4d4adc8b82eeafdb':
                raise ValueError('Контрольная сумма MEL 4 не совпала.')
        mel4 = keras.models.load_model(MEL4_PATH, compile=False)

        def mel4_score_for(path):
            with open(path, 'rb') as f:
                rgb = tf.image.decode_png(f.read(), channels=3)
            rgb = tf.image.resize(rgb, (224, 224), method='bilinear')
            return float(mel4(tf.expand_dims(rgb, 0), training=False)[0, 0])
    """)

    code("""
        # --- обучение с чекпойнтами и возобновлением (фиксированные каталоги на Drive) ---
        def latest_checkpoint(fold, stage):
            d = CKPT / f'fold_{fold}' / stage
            if not d.exists():
                return None
            files = sorted(d.glob('epoch-*.keras'), key=lambda p: int(p.stem.split('-')[-1]))
            return files[-1] if files else None

        def train_stage(fold, stage, epochs, lr, train_ds, fine_tune=False):
            d = CKPT / f'fold_{fold}' / stage
            d.mkdir(parents=True, exist_ok=True)
            ck = latest_checkpoint(fold, stage)
            if ck:
                model = keras.models.load_model(ck)          # веса + оптимизатор
                start = int(ck.stem.split('epoch-')[-1])
                print('Возобновление fold', fold, stage, 'с эпохи', start)
            else:
                start = 0
                model, base = build_model()
                if fine_tune:
                    # fine-tune стартует из сохранённой модели head
                    head_ckpt = latest_checkpoint(fold, 'head')
                    model.load_weights(head_ckpt)          # переносим веса head
                    set_finetune_trainable(base)           # размораживаем последний блок
                model.compile(optimizer=keras.optimizers.Adam(lr),
                              loss='binary_crossentropy', metrics=[keras.metrics.AUC(name='auc')])
            for epoch in range(start, epochs):
                model.fit(train_ds, epochs=1, verbose=2, class_weight={0: 1.0, 1: MEL_WEIGHT})
                temporary = d / 'pending.keras'
                model.save(temporary)
                temporary.replace(d / f'epoch-{epoch + 1}.keras')
            return model
    """)

    code("""
        # --- прогон всех фолдов разработки ---
        n_folds = int(manifest['fold'].max()) + 1
        all_preds = []
        fold_results = {}
        for fold in range(n_folds):
            test = manifest[manifest['fold'] == fold].copy()
            train = manifest[manifest['fold'] != fold].copy()

            # внутреннее деление обучающей части: 80/20 по группам, стратификация по MEL
            groups = train.groupby('group').agg(has_mel=('is_mel', 'max')).reset_index()
            tr_groups, val_groups = train_test_split(
                groups, test_size=0.2, stratify=groups['has_mel'], random_state=SEED)
            inner_train = train[train['group'].isin(tr_groups['group'])]
            inner_val = train[train['group'].isin(val_groups['group'])]

            train_ds = make_dataset(inner_train, training=True)
            model = train_stage(fold, 'head', HEAD_EPOCHS, HEAD_LR, train_ds, fine_tune=False)
            model = train_stage(fold, 'fine', FINE_EPOCHS, FINE_LR, train_ds, fine_tune=True)

            # порог на внутренней валидации (доля FP на доброкачественных)
            val_scores = predict_scores(model, inner_val)
            r = select_threshold(val_scores, inner_val['diagnostic'], inner_val['is_benign'], FP_FRAC)
            threshold = r[0] if r else None

            test_scores = predict_scores(model, test)
            test['score'] = test_scores
            test['pred'] = test_scores.astype(np.float64) >= threshold
            test['threshold'] = threshold
            test['mel4_score'] = test['path'].apply(mel4_score_for)
            test['fold'] = fold
            all_preds.append(test)

            fold_results[fold] = {
                'inner_train': int(len(inner_train)), 'inner_val': int(len(inner_val)),
                'inner_val_mel': int(inner_val['is_mel'].sum()),
                'test': int(len(test)), 'test_mel': int(test['is_mel'].sum()),
                'test_benign': int(test['is_benign'].sum()),
                'threshold': float(threshold) if threshold is not None else None,
            }
            print('fold', fold, '->', fold_results[fold])

        preds = pd.concat(all_preds, ignore_index=True)
        preds.to_csv(OUT / 'all_fold_predictions.csv', index=False)
        json.dump(fold_results, open(OUT / 'fold_results.json', 'w'), indent=2)
        print('Предсказания сохранены:', OUT / 'all_fold_predictions.csv')
    """)

    code("""
        # --- сводка по снимкам и образованиям ---
        def evaluate(sub, pred_col):
            mel = sub[sub['is_mel'] == 1]
            benign = sub[sub['is_benign']]
            out = {
                'mel_found': int((sub[pred_col] & (sub['is_mel'] == 1)).sum()),
                'mel_total': int(len(mel)),
                'fp_benign': int((sub[pred_col] & sub['is_benign']).sum()),
                'benign_total': int(len(benign)),
                'bcc_scc_flagged': int((sub[pred_col] & sub['is_skin_cancer']).sum()),
                'bcc_scc_total': int(sub['is_skin_cancer'].sum()),
                'ack_flagged': int((sub[pred_col] & (sub['diagnostic'] == 'ACK')).sum()),
                'ack_total': int((sub['diagnostic'] == 'ACK').sum()),
            }
            per_dx = {}
            for dx in ['MEL', 'BCC', 'SCC', 'ACK', 'NEV', 'SEK']:
                s = sub[sub['diagnostic'] == dx]
                per_dx[dx] = {'n': int(len(s)),
                              'flagged': int((sub[pred_col] & (sub['diagnostic'] == dx)).sum())}
            out['per_diagnosis'] = per_dx
            return out

        # MEL 4 (все строки, фиксированный порог)
        preds['mel4_pred'] = preds['mel4_score'] >= MEL4_THRESHOLD
        m4_img = evaluate(preds, 'mel4_pred')
        m4_lesion = evaluate(preds.groupby('lesion_key', as_index=False)
                             .agg({'is_mel': 'max', 'is_benign': 'max', 'is_skin_cancer': 'max',
                                   'diagnostic': 'first', 'mel4_pred': 'max', 'pred': 'max'}), 'mel4_pred')

        # новая модель (все строки, порог каждого фолда)
        n_img = evaluate(preds, 'pred')
        n_lesion = evaluate(preds.groupby('lesion_key', as_index=False)
                            .agg({'is_mel': 'max', 'is_benign': 'max', 'is_skin_cancer': 'max',
                                  'diagnostic': 'first', 'pred': 'max'}), 'pred')

        summary = {'mel4_by_image': m4_img, 'mel4_by_lesion': m4_lesion,
                   'new_by_image': n_img, 'new_by_lesion': n_lesion,
                   'fp_frac': FP_FRAC, 'mel4_threshold': MEL4_THRESHOLD,
                   'unassessed': 0}

        # --- 95% доверительные интервалы (кластерный бутстреп по пациентам) ---
        def bootstrap_ci(eligible, predicted, n_boot=1000):
            units = (preds.assign(eligible=eligible.astype(int), flagged=(eligible & predicted).astype(int))
                          .groupby('group')[['eligible', 'flagged']].sum().to_numpy())
            rng = np.random.default_rng(SEED)
            stats = []
            for _ in range(n_boot):
                indices = rng.integers(len(units), size=len(units))
                denominator, numerator = units[indices].sum(axis=0)
                if denominator:
                    stats.append(numerator / denominator)
            lo, hi = np.percentile(stats, [2.5, 97.5])
            return float(lo), float(hi)

        for model_name, col in [('new_by_image', 'pred'), ('mel4_by_image', 'mel4_pred')]:
            summary[model_name]['ci_mel_sensitivity_95'] = bootstrap_ci(preds['is_mel'] == 1, preds[col])
            summary[model_name]['ci_fp_rate_95'] = bootstrap_ci(preds['is_benign'], preds[col])

        (OUT / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')

        print('=== MEL 4 (по снимкам) ==='); print(json.dumps(m4_img, ensure_ascii=False, indent=2))
        print('=== новая модель (по снимкам) ==='); print(json.dumps(n_img, ensure_ascii=False, indent=2))
        print('=== новая модель (по образованиям) ==='); print(json.dumps(n_lesion, ensure_ascii=False, indent=2))
    """)

    code("""
        from google.colab import files
        bundle = shutil.make_archive(str(OUT), 'zip', root_dir=OUT)
        files.download(bundle)
    """)

    metadata = {
        'colab': {'provenance': [], 'gpuType': 'T4'},
        'accelerator': 'GPU',
        'kernelspec': {'name': 'python3', 'display_name': 'Python 3'},
        'language_info': {'name': 'python'},
    }
    NOTEBOOK.write_text(json.dumps(
        dict(cells=cells, metadata=metadata, nbformat=4, nbformat_minor=0),
        ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
    print('Notebook:', NOTEBOOK.name, NOTEBOOK.stat().st_size, 'bytes')


if __name__ == '__main__':
    build_notebook()
