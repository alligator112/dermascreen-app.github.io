"""Freeze the audited HAM10000 split and build the standalone Colab notebook."""

import base64
from collections import Counter
import gzip
import hashlib
import io
import json
from pathlib import Path
from textwrap import dedent
from urllib.request import urlopen

import pandas as pd


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
V1 = ROOT / 'model/experiments/ham10000_grouped_v1'
V2 = ROOT / 'model/experiments/ham10000_grouped_v2'
NOTEBOOK = HERE / 'DermaScreen_Grouped_Colab.ipynb'
PARTS = ('train', 'val', 'test')
MIRROR = 'ShiroOnigami23/skin-cancer-ham10000-dataset'
MIRROR_REV = '884172701fa161b580b265c84fb43e24a280c87f'
METADATA_SHA = '06aee5e603d313ba69de38263053c792a1dff030eb9c44a96ceb477ceefb99a5'
DUPLICATES_SHA = 'fafe916c6a97c4d6c6de3c7c93eae1f7eb601680692c25ea82c8ef595fca73c7'
DUPLICATES_URL = (
    'https://raw.githubusercontent.com/kakumarabhishek/Corrected-Skin-Image-Datasets/'
    'ac655ac5a5b93264c57d69d6d520778d915bfc89/DermaMNIST/'
    'HAM10000_DuplicateConfirmation/AnalysesOutputFiles/newly_discovered_duplicates.csv'
)
V1_SHA = {
    'train': '5ded8d709df997deab4c5578dfe5c99fe7b099c6e0090433ed076d22f835dcd7',
    'val': '78db6b7d514c5a5242813d3567ae7866acfe972f75ea53ed2baf1c4502956ffd',
    'test': '1e13adf999fbbb4e4b63bb820e6f8df21e50df40b6b47e338f7a4a37b1f332e8',
}


def digest(value):
    return hashlib.sha256(value).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def freeze_split():
    inputs = []
    for name in PARTS:
        data = (V1 / f'{name}.csv').read_bytes()
        require(digest(data) == V1_SHA[name], f'Не совпала контрольная сумма {name}.csv v1')
        inputs.append(pd.read_csv(io.BytesIO(data)).assign(original_part=name))
    table = pd.concat(inputs, ignore_index=True)
    images = table.set_index('image_id')
    require(images.index.is_unique, 'Разбиение содержит повторяющийся image_id')
    for name in PARTS:
        print(name, 'v1', int((table.original_part == name).sum()))

    with urlopen(DUPLICATES_URL, timeout=15) as response:
        published = response.read()
    require(digest(published) == DUPLICATES_SHA, 'Изменился опубликованный список пар')
    duplicate_table = pd.read_csv(io.BytesIO(published))
    pairs = [
        (Path(a).stem, Path(b).stem)
        for a, b in duplicate_table[['from_img', 'to_img']].itertuples(index=False, name=None)
    ]
    require(len(pairs) == 18, 'Ожидалось 18 опубликованных пар')
    parent = {}

    def root(lesion):
        while lesion in parent:
            lesion = parent[lesion]
        return lesion

    for a, b in pairs:
        first = root(images.at[a, 'lesion_id'])
        second = root(images.at[b, 'lesion_id'])
        if first != second:
            parent[max(first, second)] = min(first, second)

    table['group_id'] = table.lesion_id.map(root)
    require(table.groupby('group_id').dx.nunique().max() == 1,
            'Одна группа содержит конфликтующие диагнозы')
    priority = {name: order for order, name in enumerate(PARTS)}
    table['part'] = table.groupby('group_id').original_part.transform(
        lambda parts: max(parts, key=priority.__getitem__)
    )
    assignments = table.set_index('image_id').part
    require(all(assignments[a] == assignments[b] for a, b in pairs),
            'Опубликованная пара разделена между частями')
    require(table.groupby('lesion_id').part.nunique().max() == 1, 'Пересечение по lesion_id')
    changed = table[table.part != table.original_part]
    print('Moved images:', len(changed), Counter(zip(changed.original_part, changed.part)))

    files = {}
    sizes = {}
    fields = ['image_id', 'lesion_id', 'dx', 'label', 'group_id']
    for name in PARTS:
        part = table[table.part == name].sort_values('image_id')
        require(part.dx.nunique() == 7, f'Не все исходные классы в {name}')
        files[name] = part[fields].to_csv(index=False, lineterminator='\n').encode()
        sizes[name] = dict(images=len(part), lesions=part.lesion_id.nunique(),
                           groups=part.group_id.nunique(), classes=part.dx.value_counts().to_dict())
        print(name, 'v2:', sizes[name])
    summary = dict(
        name='ham10000_grouped_v2', sizes=sizes, moved_images=len(changed),
        known_duplicate_pairs=len(pairs),
        known_cross_partition_pairs_v1=sum(
            images.at[a, 'original_part'] != images.at[b, 'original_part'] for a, b in pairs
        ),
        known_cross_partition_pairs_v2=0,
        duplicate_pairs_url=DUPLICATES_URL, duplicate_pairs_sha256=DUPLICATES_SHA,
        metadata_sha256=METADATA_SHA, dataset_mirror=MIRROR, dataset_revision=MIRROR_REV,
        source_checksums=V1_SHA, sha256={name: digest(data) for name, data in files.items()},
    )
    V2.mkdir(parents=True, exist_ok=True)
    for name, data in files.items():
        (V2 / f'{name}.csv').write_bytes(data)
    (V2 / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
    changed[['image_id', 'lesion_id', 'group_id', 'original_part', 'part']].to_csv(
        V2 / 'moves.csv', index=False, lineterminator='\n'
    )
    return files, summary


def build_notebook(files, summary):
    cells = []

    def markdown(source):
        cells.append({'cell_type': 'markdown', 'metadata': {}, 'source': dedent(source).strip()})

    def code(source):
        source = dedent(source).strip() + '\n'
        compile(source, '<colab cell>', 'exec')
        cells.append({'cell_type': 'code', 'metadata': {}, 'source': source,
                      'execution_count': None, 'outputs': []})

    markdown("""
        # ДермаСкрин — MobileNetV2 на HAM10000 grouped v2

        Учебный эксперимент на дерматоскопических снимках. Обучение с весов ImageNet,
        подбор модели и порога на валидации, итоговая оценка на отложенном тесте.
        Части разнесены по образованиям и по 18 опубликованным парам,
        которые относятся к одним образованиям. Данных о пациентах нет.

        Выберите GPU в Colab и выполните ячейки по порядку. Результаты сохраняются
        в архиве запуска. Последняя ячейка скачивает архив на компьютер.
    """)

    code("""
        import base64, gzip, hashlib, io, json, shutil, sys
        from datetime import datetime, timezone
        from pathlib import Path

        import numpy as np
        import pandas as pd
        import sklearn
        import tensorflow as tf
        from tensorflow import keras
        from sklearn.metrics import (
            average_precision_score, confusion_matrix, precision_recall_curve, roc_auc_score
        )

        SEED = 42
        IMAGE_SIZE = (224, 224)
        BATCH_SIZE = 32
        HEAD_EPOCHS = 10
        FINE_EPOCHS = 6
        GPU_REQUIRED = True
        DATA_DIR = Path('/content/ham10000')
        RUN_ID = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
        OUT = Path('/content') / f'dermascreen-grouped-v2-{RUN_ID}'
        HIGH_CODES = {'mel', 'bcc', 'akiec'}
        DX_CODES = {'mel', 'bcc', 'akiec', 'nv', 'bkl', 'df', 'vasc'}

        def require(condition, message):
            if not condition:
                raise ValueError(message)

        tf.keras.utils.set_random_seed(SEED)
        gpus = tf.config.list_physical_devices('GPU')
        print('Python', sys.version.split()[0], '| TF', tf.__version__,
              '| Keras', keras.__version__, '| sklearn', sklearn.__version__)
        print('GPU:', [tf.config.experimental.get_device_details(gpu) for gpu in gpus])
        if GPU_REQUIRED and not gpus:
            raise RuntimeError('В Colab выберите GPU и повторно запустите ячейки.')
        OUT.mkdir(parents=True, exist_ok=True)
    """)

    embedded = {name: base64.b64encode(gzip.compress(data, mtime=0)).decode()
                for name, data in files.items()}
    code(
        'SPLIT_SUMMARY = ' + repr(summary) + '\n' +
        'COMPRESSED_CSV = ' + repr(embedded) + '\n' +
        dedent("""
            parts = {}
            for name, encoded in COMPRESSED_CSV.items():
                data = gzip.decompress(base64.b64decode(encoded))
                require(hashlib.sha256(data).hexdigest() == SPLIT_SUMMARY['sha256'][name],
                        f'Ошибка контрольной суммы {name}.csv')
                parts[name] = pd.read_csv(io.BytesIO(data))
                (OUT / f'{name}.csv').write_bytes(data)
            combined = pd.concat(
                [part.assign(split=name) for name, part in parts.items()], ignore_index=True
            )
            require(len(combined) == 10015 and combined.image_id.is_unique,
                    'Разбиение должно покрывать 10 015 уникальных снимков')
            for key in ('group_id', 'lesion_id'):
                require(combined.groupby(key).split.nunique().max() == 1,
                        f'Обнаружено пересечение по {key}')
            for name, part in parts.items():
                require(set(part.dx) == DX_CODES, f'В {name} отсутствуют классы')
                require(len(part) == SPLIT_SUMMARY['sizes'][name]['images'], f'Размер {name}')
                require((part.label == part.dx.isin(HIGH_CODES).astype(int)).all(),
                        f'Некорректная бинарная метка {name}')
                print(name, len(part), part.lesion_id.nunique(), part.group_id.nunique())
            (OUT / 'split_summary.json').write_text(
                json.dumps(SPLIT_SUMMARY, ensure_ascii=False, indent=2), encoding='utf-8'
            )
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

            print('Скачиваю публичную версию HAM10000. Списки эксперимента уже зафиксированы.')
            snapshot_download(
                repo_id=SPLIT_SUMMARY['dataset_mirror'], repo_type='dataset',
                revision=SPLIT_SUMMARY['dataset_revision'], local_dir=DATA_DIR,
                allow_patterns=[
                    'HAM10000_images_part_1/*.jpg', 'HAM10000_images_part_2/*.jpg',
                    'HAM10000_metadata.csv'
                ],
                max_workers=12,
            )
            paths = available_images()

        metadata_bytes = (DATA_DIR / 'HAM10000_metadata.csv').read_bytes()
        require(hashlib.sha256(metadata_bytes).hexdigest() == SPLIT_SUMMARY['metadata_sha256'],
                'Контрольная сумма метаданных отличается от локальной проверки')
        source = pd.read_csv(io.BytesIO(metadata_bytes)).set_index('image_id')
        require(source.index.is_unique, 'Дубли image_id в метаданных')
        require(set(source.index) == set(combined.image_id), 'Списки и метаданные расходятся')
        for name, part in parts.items():
            expected = source.loc[part.image_id]
            for field in ('lesion_id', 'dx'):
                require(np.array_equal(expected[field].to_numpy(), part[field].to_numpy()),
                        f'В {name} не совпадает поле {field}')
            part['path'] = part.image_id.map(paths)
            require(part.path.notna().all(), f'Отсутствуют изображения {name}')
        print('Проверены метаданные и наличие 10 015 файлов.')
    """)

    code("""
        augment = keras.Sequential([
            keras.layers.RandomFlip('horizontal_and_vertical', seed=SEED),
            keras.layers.RandomRotation(0.08, seed=SEED + 1),
            keras.layers.RandomZoom((-0.12, 0.12), seed=SEED + 2),
            keras.layers.RandomTranslation(0.05, 0.05, seed=SEED + 3),
            keras.layers.RandomContrast(0.10, seed=SEED + 4),
        ])

        def make_dataset(part, training=False):
            ds = tf.data.Dataset.from_tensor_slices((
                part.path.to_numpy(dtype=str),
                part.label.to_numpy(dtype=np.float32)[:, None],
            ))
            if training:
                ds = ds.shuffle(len(part), seed=SEED, reshuffle_each_iteration=True)

            def decode(path, label):
                rgb = tf.image.decode_jpeg(tf.io.read_file(path), channels=3)
                rgb = tf.image.resize(rgb, IMAGE_SIZE, method='bilinear')
                return rgb, label

            ds = ds.map(decode, num_parallel_calls=tf.data.AUTOTUNE).batch(BATCH_SIZE)
            if training:
                ds = ds.map(lambda images, labels: (augment(images, training=True), labels))
            return ds.prefetch(tf.data.AUTOTUNE)

        train_ds = make_dataset(parts['train'], training=True)
        val_ds = make_dataset(parts['val'])
        train_labels = parts['train'].label
        class_weight = {0: 1.0, 1: min(float((train_labels == 0).sum() / train_labels.sum()), 2.0)}

        def compile_model(model, rate):
            model.compile(
                optimizer=keras.optimizers.Adam(rate),
                loss='binary_crossentropy',
                metrics=[keras.metrics.AUC(name='roc_auc'),
                         keras.metrics.AUC(name='pr_auc', curve='PR')],
            )

        def fit_phase(model, name, epochs, rate):
            checkpoint = OUT / f'{name}.weights.h5'
            compile_model(model, rate)
            history = model.fit(
                train_ds, validation_data=val_ds, epochs=epochs, class_weight=class_weight,
                callbacks=[
                    keras.callbacks.ModelCheckpoint(
                        checkpoint, monitor='val_pr_auc', mode='max',
                        save_best_only=True, save_weights_only=True
                    ),
                    keras.callbacks.EarlyStopping(monitor='val_pr_auc', mode='max', patience=3),
                    keras.callbacks.ReduceLROnPlateau(monitor='val_loss', patience=2, factor=0.5),
                    keras.callbacks.CSVLogger(OUT / f'{name}_history.csv'),
                ],
                verbose=2,
            )
            model.load_weights(checkpoint)
            return checkpoint, max(history.history['val_pr_auc'])

        base = keras.applications.MobileNetV2(
            input_shape=IMAGE_SIZE + (3,), include_top=False, weights='imagenet'
        )
        base.trainable = False
        inputs = keras.Input(shape=IMAGE_SIZE + (3,), name='rgb')
        x = keras.layers.Rescaling(1 / 127.5, offset=-1)(inputs)
        x = base(x, training=False)
        x = keras.layers.GlobalAveragePooling2D()(x)
        x = keras.layers.Dropout(0.3)(x)
        x = keras.layers.Dense(256, activation='relu')(x)
        x = keras.layers.Dropout(0.3)(x)
        output = keras.layers.Dense(1, activation='sigmoid', name='positive_score')(x)
        model = keras.Model(inputs, output, name='dermascreen_mobilenetv2')
        print('Параметров:', model.count_params(), '| Веса классов:', class_weight)
    """)

    code("""
        head_path, head_checkpoint_pr_auc = fit_phase(model, 'head', HEAD_EPOCHS, 1e-3)
        val_y = parts['val'].label.to_numpy()
        head_p = model.predict(val_ds, verbose=0).ravel()
        head_ap = float(average_precision_score(val_y, head_p))
        print('AP на валидации после обучения головы:', round(head_ap, 4))
    """)

    code("""
        base.trainable = True
        for layer in base.layers[:-35]:
            layer.trainable = False
        for layer in base.layers:
            if isinstance(layer, keras.layers.BatchNormalization):
                layer.trainable = False

        fine_path, fine_checkpoint_pr_auc = fit_phase(model, 'fine', FINE_EPOCHS, 1e-5)
        fine_p = model.predict(val_ds, verbose=0).ravel()
        fine_ap = float(average_precision_score(val_y, fine_p))
        selected = 'fine' if fine_ap > head_ap else 'head'
        if selected == 'head':
            model.load_weights(head_path)
        val_p = fine_p if selected == 'fine' else head_p
        precision, recall, thresholds = precision_recall_curve(val_y, val_p)
        f1 = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-12)
        threshold = float(thresholds[int(np.argmax(f1))])
        print('AP на валидации:', {'head': head_ap, 'fine': fine_ap})
        print('Выбрана фаза:', selected, '| Порог по F1 на валидации:', threshold)
    """)

    code("""
        test = parts['test'].drop(columns='path').copy()
        test['score'] = model.predict(make_dataset(parts['test']), verbose=0).ravel()
        test['predicted_label'] = (test.score >= threshold).astype(int)

        def evaluate(frame):
            y, score = frame.label, frame.score
            tn, fp, fn, tp = (int(value) for value in confusion_matrix(
                y, score >= threshold, labels=[0, 1]
            ).ravel())
            mel = frame[frame.dx == 'mel']
            return {
                'n': len(frame), 'roc_auc': float(roc_auc_score(y, score)),
                'average_precision': float(average_precision_score(y, score)),
                'sensitivity': tp / (tp + fn), 'specificity': tn / (tn + fp),
                'precision': tp / (tp + fp) if tp + fp else None,
                'tn': tn, 'fp': fp, 'fn': fn, 'tp': tp,
                'melanoma_total': len(mel), 'melanoma_missed': int((mel.score < threshold).sum()),
            }

        groups = test.groupby('group_id', as_index=False).agg(
            dx=('dx', 'first'), label=('label', 'first'), score=('score', 'max')
        )
        metrics = {
            'split': SPLIT_SUMMARY['name'], 'run_id': RUN_ID, 'backbone': 'mobilenet_v2',
            'dataset_revision': SPLIT_SUMMARY['dataset_revision'], 'seed': SEED,
            'tensorflow': tf.__version__, 'keras': keras.__version__, 'sklearn': sklearn.__version__,
            'selected_phase': selected,
            'validation_ap': {'head': head_ap, 'fine': fine_ap},
            'threshold_selected_on_validation_max_f1': threshold,
            'by_image': evaluate(test), 'by_group_max_image_score': evaluate(groups),
        }
        for title, frame in [('images_by_dx', test), ('groups_by_dx', groups)]:
            metrics[title] = [
                {'dx': str(dx), 'n': len(rows), 'label': int(rows.label.iloc[0]),
                 'flagged_positive': int((rows.score >= threshold).sum())}
                for dx, rows in frame.groupby('dx', sort=True)
            ]
        print(json.dumps(metrics, ensure_ascii=False, indent=2))
        (OUT / 'metrics.json').write_text(json.dumps(metrics, indent=2), encoding='utf-8')
        test.to_csv(OUT / 'test_predictions.csv', index=False)
        model.save(OUT / 'skin_model.keras')
        config = {
            'backbone': 'mobilenet_v2', 'preprocess': 'raw_255',
            'img_size': list(IMAGE_SIZE), 'threshold': threshold,
            'class_names': {'0': 'low_risk', '1': 'high_risk'},
            'high_risk_codes': sorted(HIGH_CODES), 'low_risk_codes': sorted(DX_CODES - HIGH_CODES),
            'reference_probs': sorted(float(value) for value in val_p),
            'roc_auc': metrics['by_image']['roc_auc'],
            'average_precision': metrics['by_image']['average_precision'],
            'run_id': RUN_ID, 'split': SPLIT_SUMMARY['name'],
        }
        (OUT / 'config.json').write_text(json.dumps(config, indent=2), encoding='utf-8')
        bundle = shutil.make_archive(str(OUT), 'zip', root_dir=OUT)
        print('Готово:', bundle)
    """)

    code("""
        from google.colab import files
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
        ensure_ascii=False, indent=1
    ) + '\n', encoding='utf-8')
    print('Notebook:', NOTEBOOK.name, NOTEBOOK.stat().st_size, 'bytes')


if __name__ == '__main__':
    build_notebook(*freeze_split())

