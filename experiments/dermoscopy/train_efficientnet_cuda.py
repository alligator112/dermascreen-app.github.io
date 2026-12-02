"""Run both EfficientNet experiments on a local CUDA GPU using Keras and PyTorch."""

import argparse
import hashlib
import json
import msvcrt
import os
import shutil
import sys
import warnings
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / 'model' / 'experiments' / 'efficientnet_ham'
sys.path.insert(0, str(RUNS / 'torch_cuda_runtime'))
os.environ['KERAS_BACKEND'] = 'torch'

import keras
import numpy as np
import pandas as pd
import torch

import efficientnet_common as protocol


def sha(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def write_state(path, state):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(state, indent=2) + '\n', encoding='utf-8')
    temp.replace(path)


def save_epoch(model, path):
    temp = path.with_suffix('.tmp.keras')
    model.save(temp)
    temp.replace(path)


def restore_epoch(path):
    with warnings.catch_warnings():
        warnings.filterwarnings('error', message='Skipping variable loading for optimizer.*')
        return keras.models.load_model(path)


def dataset(frame, multiclass, batch, training=False, seed=protocol.SEED):
    labels = frame.dx.map(protocol.CLASS_TO_IDX) if multiclass else frame.label
    weights = frame.dx.map(protocol.WEIGHTS)
    return protocol.make_dataset(frame, labels.to_numpy(), weights.to_numpy(),
                                 batch=batch, training=training, seed=seed, augment_images=False)


def record(scores, frame, floor, budget):
    result = protocol.select_threshold(scores, frame.dx, frame.label, budget, floor)
    if result is None:
        return {'passed': False}
    threshold, mel_found, fp, other = result
    return {'passed': True, 'threshold': float(threshold), 'mel_found': mel_found,
            'mel_missed': int(frame.dx.eq('mel').sum()) - mel_found,
            'fp': fp, 'bcc_akiec': other}


def train_branch(output, name, parts, batch, smoke):
    multiclass = name == 'branch_b'
    loss = 'sparse_categorical_crossentropy' if multiclass else 'binary_crossentropy'
    val_ds = dataset(parts['val'], multiclass, batch)
    floor = 1 if smoke else protocol.BCC_AKIEC_MIN
    budget = 8 if smoke else protocol.FP_LIMIT
    head_epochs = 1 if smoke else protocol.HEAD_EPOCHS
    total = head_epochs + (1 if smoke else protocol.FINE_EPOCHS)
    folder = output / f'{name}_checkpoints'
    folder.mkdir(exist_ok=True)
    epochs = sorted(folder.glob('epoch-[0-9][0-9].keras'))
    completed = len(epochs)
    state = folder / 'validation.json'
    history = json.loads(state.read_text(encoding='utf-8')) if state.exists() else []
    if (completed > total or epochs != [folder / f'epoch-{n:02}.keras' for n in range(1, completed + 1)]
            or not max(0, completed - 1) <= len(history) <= completed):
        raise ValueError(f'Inconsistent checkpoints or validation history in {folder}')

    if completed:
        model = restore_epoch(epochs[-1])
        print(f'{name}: restored epoch {completed}/{total}', flush=True)
    else:
        keras.utils.set_random_seed(protocol.SEED)
        builder = protocol.build_branch_b if multiclass else protocol.build_branch_a
        model = builder(protocol.build_base(), augment_in_model=True)
        weight_ds = dataset(parts['train'].iloc[:batch], multiclass, batch)
        if not protocol.verify_weight_once(model, weight_ds, loss):
            raise ValueError(f'Sample-weight check failed for {name}')
    if model.trainable_weights[0].value.device.type != 'cuda':
        raise RuntimeError(f'{name} was not placed on CUDA')

    def validate():
        prediction = model.predict(val_ds, verbose=0)
        history.append(record(evaluation_score(prediction, multiclass), parts['val'], floor, budget))
        write_state(state, history)

    if len(history) < completed:
        validate()
    for epoch in range(completed + 1, total + 1):
        fine = epoch > head_epochs
        if epoch == 1 or epoch == head_epochs + 1:
            if fine:
                protocol.set_finetune_trainable(model.get_layer('efficientnetv2-s'))
            learning_rate = protocol.FINE_LR if fine else protocol.HEAD_LR
            model.compile(optimizer=keras.optimizers.Adam(learning_rate), loss=loss, jit_compile=False)
        train_ds = dataset(parts['train'], multiclass, batch, training=True, seed=protocol.SEED + epoch - 1)
        print(f'{name}: epoch {epoch} ({"fine" if fine else "head"})', flush=True)
        model.fit(train_ds, epochs=1, verbose=2)
        checkpoint = folder / f'epoch-{epoch:02}.keras'
        save_epoch(model, checkpoint)
        print(f'{name}: checkpoint saved: {checkpoint.name}', flush=True)
        validate()

    eligible = [n for n, row in enumerate(history, 1) if row['passed']]
    best_epoch = max(eligible, key=lambda n: (
        history[n - 1]['mel_found'], -history[n - 1]['fp'], history[n - 1]['bcc_akiec'], -n
    ), default=total)
    path = output / f'{name}.keras'
    selected = folder / f'epoch-{best_epoch:02}.keras'
    temp = path.with_suffix('.tmp.keras')
    shutil.copyfile(selected, temp)
    temp.replace(path)
    del model
    keras.backend.clear_session()
    torch.cuda.empty_cache()
    model = keras.models.load_model(path, compile=False)
    prediction = model.predict(val_ds, verbose=0)
    row = record(evaluation_score(prediction, multiclass), parts['val'], floor, budget)
    row['epoch'] = best_epoch
    print(name, row, flush=True)
    return prediction, row, history


def evaluation_score(prediction, multiclass):
    if multiclass:
        return prediction[:, 0] + prediction[:, 1] + prediction[:, 2]
    return prediction[:, 0]


def run_experiment(output, batch, smoke, gpu_name, resume):
    split = ROOT / 'model' / 'experiments' / 'ham10000_grouped_v2'
    summary = json.loads((split / 'summary.json').read_text(encoding='utf-8'))
    config_path = output / 'run_config.json'
    config = {'batch': batch, 'smoke': smoke, 'split_sha256': summary['sha256'],
              'head_epochs': protocol.HEAD_EPOCHS, 'fine_epochs': protocol.FINE_EPOCHS,
              'head_lr': protocol.HEAD_LR, 'fine_lr': protocol.FINE_LR, 'seed': protocol.SEED,
              'image_size': list(protocol.IMG), 'classes': protocol.CLASSES, 'weights': protocol.WEIGHTS,
              'fp_limit': protocol.FP_LIMIT, 'bcc_akiec_min': protocol.BCC_AKIEC_MIN,
              'precision': 'mixed_float16', 'keras': keras.__version__, 'torch': str(torch.__version__)}
    if resume:
        if not config_path.is_file():
            raise ValueError(f'No resumable run configuration: {config_path}')
        saved_config = json.loads(config_path.read_text(encoding='utf-8'))
        config['batch'] = saved_config['batch'] if batch is None else batch
        config['smoke'] = saved_config['smoke'] if smoke is None else smoke
        if config != saved_config:
            raise ValueError('Resume settings or installed versions differ from the saved run')
    else:
        config['batch'] = 8 if batch is None else batch
        config['smoke'] = bool(smoke)
        write_state(config_path, config)
    batch, smoke = config['batch'], config['smoke']
    parts = {}
    fields = ['image_id', 'dx', 'label']
    for part, expected in summary['sha256'].items():
        path = split / f'{part}.csv'
        if sha(path) != expected:
            raise ValueError(f'Split checksum mismatch: {part}')
        snapshot = output / path.name
        if snapshot.exists():
            if sha(snapshot) != expected:
                raise ValueError(f'Checkpoint split checksum mismatch: {part}')
        else:
            temp = snapshot.with_suffix('.tmp')
            shutil.copyfile(path, temp)
            temp.replace(snapshot)
        if part != 'test':
            frame = pd.read_csv(path)
            if smoke:
                frame = frame.groupby('dx').head(2).reset_index(drop=True)
            frame['path'] = [str(ROOT / 'data' / 'images' / f'{name}.jpg') for name in frame.image_id]
            parts[part] = frame

    baseline = ROOT / 'model' / 'experiments' / 'mel_reduce_misses' / '20261127T045257Z' / 'val_scores.csv'
    reference = pd.read_csv(baseline, float_precision='round_trip').set_index('image_id').experiment
    validation = parts['val'][fields].copy()
    validation['mel4_score'] = validation.image_id.map(reference)
    manifest = {'run_id': output.name, 'runtime': 'keras_torch_cuda', 'gpu_names': [gpu_name],
                'batch': batch, 'precision_policy': 'mixed_float16', 'seed': protocol.SEED,
                'img': list(protocol.IMG), 'split_sha256': summary['sha256'], 'class_map': protocol.CLASSES,
                'high_codes': sorted(protocol.HIGH_CODES), 'fp_limit': protocol.FP_LIMIT,
                'bcc_akiec_min': protocol.BCC_AKIEC_MIN, 'rows': {}, 'histories': {}, 'checkpoint_sha256': {}}
    for branch in ('branch_a', 'branch_b'):
        prediction, row, history = train_branch(output, branch, parts, batch, smoke)
        manifest['rows'][branch] = row
        manifest['histories'][branch] = history
        manifest['checkpoint_sha256'][branch] = sha(output / f'{branch}.keras')
        if branch == 'branch_a':
            validation['branch_a_score'] = prediction[:, 0]
        else:
            validation['branch_b_overall'] = evaluation_score(prediction, True)
            for i, dx in enumerate(protocol.CLASSES):
                validation[f'branch_b_p_{dx}'] = prediction[:, i]
        validation.to_csv(output / 'val_scores.tmp', index=False)
        (output / 'val_scores.tmp').replace(output / 'val_scores.csv')
        write_state(output / 'manifest.json', manifest)
    base_row = record(validation.mel4_score.to_numpy(), validation,
                      1 if smoke else protocol.BCC_AKIEC_MIN, 8 if smoke else protocol.FP_LIMIT)
    manifest['rows']['mel4'] = base_row
    manifest['validation_goal_met'] = base_row['passed'] and any(
        row['passed'] and row['mel_found'] >= base_row['mel_found'] + 5
        for row in (manifest['rows']['branch_a'], manifest['rows']['branch_b']))
    write_state(output / 'manifest.json', manifest)
    print('Run artifacts:', output, flush=True)


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument('--batch', type=int)
    args.add_argument('--smoke', action='store_true', default=None)
    args.add_argument('--resume', type=Path, metavar='RUN_DIR', help='Continue an existing run')
    options = args.parse_args()
    if options.batch is not None and options.batch < 1:
        args.error('--batch must be positive')
    if not torch.cuda.is_available() or keras.backend.backend() != 'torch':
        raise RuntimeError('Keras with PyTorch CUDA could not access an NVIDIA GPU')
    keras.mixed_precision.set_global_policy('mixed_float16')
    gpu_name = torch.cuda.get_device_name()
    print(f'Using {gpu_name}, Keras {keras.__version__}, torch {torch.__version__}', flush=True)
    if options.resume:
        output = options.resume.resolve(strict=True)
    else:
        run_id = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
        output = RUNS / (run_id + ('-cuda-smoke' if options.smoke else '-cuda'))
        output.mkdir(exist_ok=False)
    print('Checkpoint directory:', output, flush=True)
    with (output / '.run.lock').open('a+b') as lock:
        lock.seek(0)
        try:
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as exc:
            raise RuntimeError(f'Another process is using {output}') from exc
        run_experiment(output, options.batch, options.smoke, gpu_name, resume=options.resume is not None)


if __name__ == '__main__':
    main()
