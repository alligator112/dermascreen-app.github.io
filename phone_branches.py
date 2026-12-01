# -*- coding: utf-8 -*-
"""
Этап 1 (Flash). Две ветки для эксперимента «MEL + BCC/SCC на обычных фото».

Ветки:
  multiclass — MobileNetV2, 6 классов (MEL, BCC, SCC, ACK, NEV, SEK), softmax.
               Балл MEL = p(MEL), балл BCC+SCC = p(BCC) + p(SCC).
  dualhead   — MobileNetV2, два выхода: mel_score (MEL) и cancer_score (BCC/SCC).

Общая часть: RGB 224×224, ImageNet-основа, Rescaling 1/127.5-1, обработка PNG,
два этапа (голова → fine-tune), аугментации и оптимизатор как в прошлом прогоне.

Дисбаланс и повторные снимки: веса считаются ТОЛЬКО по обучающей части.
  w_класса = clip(N / (K · N_класса), 1, 20)  (K — число классов/выходов),
  на снимок = w_класса / (число снимков этого образования в обучающей части),
  затем нормировка на среднее 1. Так редкий MEL не подавляется, а образование
  с несколькими фото не весит больше одного.

Единый формат результатов (два балла + идентификаторы), см. RESULTS_COLUMNS.

Совместный подбор двух порогов — select_two_thresholds() (реализовано на этапе 2).
"""

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras

SEED = 42
IMG = (224, 224)
BATCH = 32
HEAD_EPOCHS = 10
HEAD_LR = 1e-3
FINE_EPOCHS = 5
FINE_LR = 1e-5
WEIGHT_CAP = 20.0

DX_ORDER = ['MEL', 'BCC', 'SCC', 'ACK', 'NEV', 'SEK']
DX_INDEX = {dx: i for i, dx in enumerate(DX_ORDER)}
TASKS = ('multiclass', 'dualhead')

#: Канонический формат предсказаний одной ветки на одном фолде.
RESULTS_COLUMNS = ['img_id', 'patient_id', 'group', 'lesion_key', 'diagnostic',
                   'fold', 'variant', 'split', 'mel_score', 'cancer_score']


# ---------------------------------------------------------------- метки ----
def prepare_labels(df):
    """Добавляет class_index, y_mel (MEL=1) и y_cancer (BCC или SCC=1)."""
    df = df.copy()
    unknown = set(df['diagnostic']) - set(DX_ORDER)
    if unknown:
        raise ValueError(f'Неизвестные диагнозы: {sorted(unknown)}')
    df['class_index'] = df['diagnostic'].map(DX_INDEX).astype(np.int32)
    df['y_mel'] = (df['diagnostic'] == 'MEL').astype(np.float32)
    df['y_cancer'] = df['diagnostic'].isin(['BCC', 'SCC']).astype(np.float32)
    return df


# ------------------------------------------------------------- модели ----
def _base():
    base = keras.applications.MobileNetV2(input_shape=IMG + (3,),
                                          include_top=False, weights='imagenet')
    base.trainable = False
    return base


def build_model(task):
    """Возвращает (model, base). Выходы: multiclass -> 6 softmax; dualhead -> 2 sigmoid."""
    if task not in TASKS:
        raise ValueError(f'task должен быть одним из {TASKS}')
    base = _base()
    inputs = keras.Input(shape=IMG + (3,), name='rgb')
    x = keras.layers.Rescaling(1 / 127.5, offset=-1)(inputs)   # [0,255] -> [-1,1]
    x = base(x, training=False)
    x = keras.layers.GlobalAveragePooling2D()(x)
    x = keras.layers.Dropout(0.3)(x)
    x = keras.layers.Dense(128, activation='relu')(x)
    x = keras.layers.Dropout(0.3)(x)
    if task == 'multiclass':
        out = keras.layers.Dense(len(DX_ORDER), activation='softmax', name='class_prob')(x)
        return keras.Model(inputs, out, name='phone_multiclass'), base
    mel = keras.layers.Dense(1, activation='sigmoid', name='mel_score')(x)
    cancer = keras.layers.Dense(1, activation='sigmoid', name='cancer_score')(x)
    return keras.Model(inputs, [mel, cancer], name='phone_dualhead'), base


def set_finetune_trainable(base):
    base.trainable = True
    for layer in base.layers[:-35]:
        layer.trainable = False
    for layer in base.layers:
        if isinstance(layer, keras.layers.BatchNormalization):
            layer.trainable = False


def compile_model(model, task, lr):
    if task == 'multiclass':
        model.compile(optimizer=keras.optimizers.Adam(lr),
                      loss='sparse_categorical_crossentropy',
                      metrics=[keras.metrics.SparseCategoricalAccuracy(name='acc')])
    else:
        model.compile(optimizer=keras.optimizers.Adam(lr),
                      loss=['binary_crossentropy', 'binary_crossentropy'],
                      metrics=[keras.metrics.AUC(name='auc'),
                               keras.metrics.AUC(name='auc')])
    return model


# ------------------------------------------------------------- данные ----
def _augmenter():
    return keras.Sequential([
        keras.layers.RandomFlip('horizontal_and_vertical', seed=SEED),
        keras.layers.RandomRotation(0.15, seed=SEED + 1),
        keras.layers.RandomZoom((-0.15, 0.15), seed=SEED + 2),
        keras.layers.RandomTranslation(0.08, 0.08, seed=SEED + 3),
        keras.layers.RandomContrast(0.15, seed=SEED + 4),
        keras.layers.RandomBrightness(0.15, seed=SEED + 5),
    ])


def make_dataset(part, task, training=False, batch=BATCH, with_weights=False, weights=None):
    """part: DataFrame с 'path'. Вход — только изображение (PNG 224×224).

    with_weights=True прикрепляет веса третьим элементом батча (Keras 3 не принимает
    sample_weight отдельным аргументом при x=tf.data.Dataset). weights позволяет
    подставить свои веса (например, нули для проверки соответствия выходам).
    """
    if task not in TASKS:
        raise ValueError(f'task должен быть одним из {TASKS}')
    paths = part['path'].to_numpy(dtype=str)
    if task == 'multiclass':
        labels = part['class_index'].to_numpy(dtype=np.int32)
    else:
        # кортеж меток: Keras 3 принимает веса для двух выходов только кортежем
        labels = (part['y_mel'].to_numpy(dtype=np.float32),
                  part['y_cancer'].to_numpy(dtype=np.float32))
    if with_weights:
        ds = tf.data.Dataset.from_tensor_slices(
            (paths, labels, sample_weights(part, task) if weights is None else weights))
    else:
        ds = tf.data.Dataset.from_tensor_slices((paths, labels))

    def decode(path, *rest):
        rgb = tf.image.decode_png(tf.io.read_file(path), channels=3)
        rgb = tf.image.resize(rgb, IMG, method='bilinear')
        return (rgb, *rest)

    ds = ds.map(decode, num_parallel_calls=tf.data.AUTOTUNE)
    if training:
        ds = ds.cache().shuffle(len(part), seed=SEED, reshuffle_each_iteration=True).batch(batch)
        aug = _augmenter()
        ds = ds.map(lambda imgs, labs, *rest: ((aug(imgs, training=True), labs, *rest)))
    else:
        ds = ds.batch(batch)
    return ds.prefetch(tf.data.AUTOTUNE)


def sample_weights(part, task):
    """Веса снимков по обучающей части: класс (с потолком 20) ÷ число фото образования, среднее 1.

    Для multiclass — np.ndarray[n]; для dualhead — кортеж из двух векторов
    (веса mel_score, веса cancer_score) в том же порядке, что выходы модели.
    """
    if task not in TASKS:
        raise ValueError(f'task должен быть одним из {TASKS}')
    n = len(part)
    if n == 0:
        raise ValueError('Пустая обучающая часть.')
    lesion_counts = part.groupby('lesion_key')['img_id'].transform('count').to_numpy(dtype=np.float64)
    lesion_factor = 1.0 / lesion_counts

    def balanced(target, k):
        pos = float(target.sum())
        neg = float(n - pos)
        if pos == 0:
            return np.ones(n)
        # потолок на отношение классов, чтобы редкий класс не подавил остальные
        w_pos = min(max((n / (k * pos)), 1.0), WEIGHT_CAP)
        w_neg = min(max((n / (k * neg)), 1.0), WEIGHT_CAP) if neg > 0 else 1.0
        return np.where(target > 0, w_pos, w_neg)

    if task == 'multiclass':
        per_class = []
        for i in range(len(DX_ORDER)):
            cnt = int((part['class_index'] == i).sum())
            per_class.append(min(max(n / (len(DX_ORDER) * cnt), 1.0), WEIGHT_CAP) if cnt else 1.0)
        class_w = np.array(per_class)[part['class_index'].to_numpy()]
        w = class_w * lesion_factor
        return (w / w.mean()).astype(np.float32)
    w_mel = balanced(part['y_mel'].to_numpy(), 2) * lesion_factor
    w_cancer = balanced(part['y_cancer'].to_numpy(), 2) * lesion_factor
    return ((w_mel / w_mel.mean()).astype(np.float32),
            (w_cancer / w_cancer.mean()).astype(np.float32))


# ------------------------------------------------------------- баллы ----
def scores_for(model, part, task, batch=BATCH):
    """Возвращает (mel_scores, cancer_scores) в [0,1]."""
    ds = make_dataset(part, task, training=False, batch=batch)
    out = model.predict(ds, verbose=0)
    if task == 'multiclass':
        prob = np.asarray(out, dtype=np.float64)
        mel = prob[:, DX_INDEX['MEL']]
        cancer = prob[:, DX_INDEX['BCC']] + prob[:, DX_INDEX['SCC']]
    else:
        mel = np.asarray(out[0], dtype=np.float64).ravel()
        cancer = np.asarray(out[1], dtype=np.float64).ravel()
    if not np.isfinite(mel).all() or not np.isfinite(cancer).all():
        raise ValueError('Модель вернула некорректный балл.')
    return mel, cancer


# ------------------------------------------------- единый формат ----
def format_results(part, mel_scores, cancer_scores, variant, split):
    """Канонический DataFrame предсказаний: два балла + идентификаторы."""
    if len(part) != len(mel_scores) or len(part) != len(cancer_scores):
        raise ValueError('Длины part и баллов не совпадают.')
    df = pd.DataFrame({
        'img_id': part['img_id'].to_numpy(),
        'patient_id': part['patient_id'].to_numpy(),
        'group': part['group'].to_numpy(),
        'lesion_key': part['lesion_key'].to_numpy(),
        'diagnostic': part['diagnostic'].to_numpy(),
        'fold': part['fold'].to_numpy(),
        'variant': variant,
        'split': split,
        'mel_score': np.asarray(mel_scores, dtype=np.float64),
        'cancer_score': np.asarray(cancer_scores, dtype=np.float64),
    })
    return df[RESULTS_COLUMNS]


def add_signal(df, mel_threshold, cancer_threshold):
    """Общий сигнал «хотя бы один порог достигнут» + отметки по отдельным порогам."""
    out = df.copy()
    out['mel_hit'] = out['mel_score'] >= mel_threshold
    out['cancer_hit'] = out['cancer_score'] >= cancer_threshold
    out['signal'] = out['mel_hit'] | out['cancer_hit']
    out['mel_threshold'] = mel_threshold
    out['cancer_threshold'] = cancer_threshold
    return out


# ------------------------------------------------- пороги (контракт) ----
def select_two_thresholds(mel_scores, cancer_scores, diagnostic, is_benign, *,
                          fp_limit_frac=27 / 477.0, fp_limit_count=None):
    """Совместный подбор двух порогов (реализовано на этапе 2).

    Вход:
      mel_scores, cancer_scores : np.ndarray[n] — баллы в [0,1];
      diagnostic                : np.ndarray[n] — исходный диагноз (MEL/BCC/SCC/ACK/NEV/SEK);
      is_benign                 : np.ndarray[n] — True для NEV/SEK (знаменатель ложных сигналов);
      fp_limit_frac             : допустимая доля ложных сигналов на NEV/SEK (по умолчанию 27/477);
      fp_limit_count            : абсолютный лимит ложных сигналов; если задан — приоритетнее доли.

    Сигнал: (mel_score >= t1) ИЛИ (cancer_score >= t2). На доброкачественных ложный
    сигнал считается ОДИН раз, даже если сработали оба порога.

    Порядок критериев (из План/26), для максимизирующего ключа:
      1) max MEL recall (эквивалентно max mel_found при фиксированном mel_total);
      2) при равенстве max среднего (BCC recall, SCC recall);
      3) при равенстве min FP на NEV/SEK;
      4) детерминированный tie-break: меньший порог MEL, затем меньший порог BCC/SCC
         (порог «никогда» = +inf, поэтому проигрывает любому конечному при равных счётчиках).

    Повторяющиеся баллы сворачиваются через np.unique (равные баллы всегда вместе).
    Вариант без срабатываний допустим и всегда существует (FP=0): возвращает
    mel_threshold=None, cancer_threshold=None. Порог выбирается только на переданной
    выборке (внутренняя валидация фолда), отложенный фолд сюда не передавать.

    Выход — dict с mel_threshold, cancer_threshold, valid и фактическими счётчиками.
    """
    mel_scores = np.asarray(mel_scores, dtype=np.float64)
    cancer_scores = np.asarray(cancer_scores, dtype=np.float64)
    diagnostic = np.asarray(diagnostic)
    is_benign = np.asarray(is_benign, dtype=bool)
    n = len(mel_scores)
    if not (n == len(cancer_scores) == len(diagnostic) == len(is_benign)):
        raise ValueError('Все входы должны быть одной длины.')
    if n == 0:
        raise ValueError('Пустая выборка.')
    if not (np.isfinite(mel_scores).all() and np.isfinite(cancer_scores).all()):
        raise ValueError('Баллы должны быть конечными.')
    if ((mel_scores < 0) | (mel_scores > 1) | (cancer_scores < 0) | (cancer_scores > 1)).any():
        raise ValueError('Баллы должны лежать в [0,1].')

    is_mel = diagnostic == 'MEL'
    is_bcc = diagnostic == 'BCC'
    is_scc = diagnostic == 'SCC'
    is_ack = diagnostic == 'ACK'
    mel_total = int(is_mel.sum())
    bcc_total = int(is_bcc.sum())
    scc_total = int(is_scc.sum())
    benign_total = int(is_benign.sum())

    if fp_limit_count is not None:
        fp_limit = int(fp_limit_count)
    else:
        fp_limit = int(np.floor(benign_total * fp_limit_frac + 1e-9))
    if fp_limit < 0:
        raise ValueError('Лимит ложных сигналов не может быть отрицательным.')

    def recall(found, total):
        return (found / total) if total else 0.0

    def arm_candidates(scores):
        """Пороги-кандидаты: уникальные баллы (минимальный из них даёт «всегда»)
        + None («никогда»). Отдельный порог 0.0 не нужен — он дублирует минимум."""
        vals = np.unique(scores)
        cands = [(float(v), float(v)) for v in vals]
        cands.append((np.inf, None))
        return cands

    mel_cands = arm_candidates(mel_scores)
    can_cands = arm_candidates(cancer_scores)
    mel_hits = [mel_scores >= t for t, _ in mel_cands]
    can_hits = [cancer_scores >= t for t, _ in can_cands]

    def tie_rank(t):
        return -np.inf if t is None else -float(t)

    best_key = None
    best = None
    for i, (_, m_out) in enumerate(mel_cands):
        mh = mel_hits[i]
        for j, (_, c_out) in enumerate(can_cands):
            signal = mh | can_hits[j]
            fp = int((signal & is_benign).sum())
            if fp > fp_limit:
                continue
            mel_found = int((signal & is_mel).sum())
            bcc_found = int((signal & is_bcc).sum())
            scc_found = int((signal & is_scc).sum())
            ack_found = int((signal & is_ack).sum())
            mean_bc = (recall(bcc_found, bcc_total) + recall(scc_found, scc_total)) / 2.0
            key = (mel_found, mean_bc, -fp, tie_rank(m_out), tie_rank(c_out))
            if best_key is None or key > best_key:
                best_key = key
                best = (m_out, c_out, mel_found, bcc_found, scc_found, fp, ack_found)

    mel_thr, can_thr, mel_found, bcc_found, scc_found, fp, ack_found = best
    return {
        'mel_threshold': mel_thr,
        'cancer_threshold': can_thr,
        'valid': True,
        'fp_limit': fp_limit,
        'fp_limit_frac': float(fp_limit_frac),
        'mel_found': mel_found, 'mel_total': mel_total,
        'bcc_found': bcc_found, 'bcc_total': bcc_total,
        'scc_found': scc_found, 'scc_total': scc_total,
        'ack_flagged': ack_found, 'ack_total': int(is_ack.sum()),
        'fp_benign': fp, 'benign_total': benign_total,
        'mel_recall': recall(mel_found, mel_total),
        'mean_cancer_recall': (recall(bcc_found, bcc_total) + recall(scc_found, scc_total)) / 2.0,
    }


# ------------------------------------------------- метрики (для отчёта) ----
def _metrics_from_signal(d):
    """Общая сводка по DataFrame со столбцом 'signal' (по снимкам или образованиям)."""
    per_dx = {}
    for dx in DX_ORDER:
        sub = d[d['diagnostic'] == dx]
        per_dx[dx] = {'n': int(len(sub)), 'flagged': int(sub['signal'].sum())}
    is_mel = d['diagnostic'] == 'MEL'
    is_benign = d['diagnostic'].isin(['NEV', 'SEK'])
    return {
        'mel': {'found': int((is_mel & d['signal']).sum()), 'total': int(is_mel.sum())},
        'benign': {'fp': int((is_benign & d['signal']).sum()), 'total': int(is_benign.sum())},
        'bcc': per_dx['BCC'], 'scc': per_dx['SCC'], 'ack': per_dx['ACK'],
        'nev': per_dx['NEV'], 'sek': per_dx['SEK'],
        'per_diagnosis': per_dx,
    }


def evaluate(df, mel_threshold, cancer_threshold):
    """Сводка по снимкам при заданных порогах. FP на NEV/SEK — один раз."""
    d = add_signal(df, mel_threshold, cancer_threshold)
    out = _metrics_from_signal(d)
    is_benign = d['diagnostic'].isin(['NEV', 'SEK'])
    out['double_hit_benign'] = int((is_benign & d['mel_hit'] & d['cancer_hit']).sum())
    return out


def evaluate_by_lesion(df, mel_threshold, cancer_threshold):
    """Сводка по образованиям: образование отмечено, если отмечен хотя бы один снимок."""
    d = add_signal(df, mel_threshold, cancer_threshold)
    agg = d.groupby('lesion_key', as_index=False).agg({
        'diagnostic': 'first', 'patient_id': 'first', 'signal': 'max'})
    return _metrics_from_signal(agg)
