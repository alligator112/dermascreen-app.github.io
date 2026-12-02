"""Recompute the locked EfficientNet comparison on local HAM10000 images."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf

from efficientnet_common import CLASSES, HIGH_CODES, select_threshold


ROOT = Path(__file__).resolve().parents[2]
EXPERIMENTS = ROOT / 'model' / 'experiments'
SPLIT = EXPERIMENTS / 'ham10000_grouped_v2'
MEL4 = EXPERIMENTS / 'mel_reduce_misses' / '20261127T045257Z'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def stats(frame, decisions):
    mel = frame.dx.eq('mel').to_numpy()
    negative = frame.label.eq(0).to_numpy()
    by_diagnosis = {
        dx: {'total': int(mask.sum()), 'flagged': int((mask & decisions).sum())}
        for dx in CLASSES if (mask := frame.dx.eq(dx).to_numpy()).any()
    }
    return {
        'images': len(frame), 'mel_total': int(mel.sum()),
        'mel_missed': int((mel & ~decisions).sum()),
        'negative_total': int(negative.sum()), 'false_signals': int((negative & decisions).sum()),
        'by_diagnosis': by_diagnosis,
    }


def predict(frame, checkpoint, image_size, multiclass):
    def load_image(filename):
        rgb = tf.image.decode_jpeg(tf.io.read_file(filename), channels=3)
        return tf.image.resize(rgb, image_size, method='bilinear')

    folder = ROOT / 'data' / 'images'
    files = [str(folder / f'{image_id}.jpg') for image_id in frame.image_id]
    dataset = tf.data.Dataset.from_tensor_slices(files)
    dataset = dataset.map(load_image, num_parallel_calls=tf.data.AUTOTUNE).batch(32).prefetch(1)
    model = tf.keras.models.load_model(checkpoint, compile=False)
    predictions = model.predict(dataset, verbose=0)
    require(predictions.shape == (len(frame), len(CLASSES) if multiclass else 1),
            f'Unexpected output dimensions: {checkpoint.name}')
    require(np.isfinite(predictions).all(), f'Nonfinite predictions: {checkpoint.name}')
    if not multiclass:
        return predictions[:, 0].astype(np.float64)
    return (predictions[:, 0] + predictions[:, 1] + predictions[:, 2]).astype(np.float64)


def compare(run_dir):
    manifest = json.loads((run_dir / 'manifest.json').read_text(encoding='utf-8'))
    split_summary = json.loads((SPLIT / 'summary.json').read_text(encoding='utf-8'))
    require(manifest['split_sha256'] == split_summary['sha256'], 'Split manifest differs from HAM v2')
    require(manifest['class_map'] == CLASSES and set(manifest['high_codes']) == HIGH_CODES,
            'Class map differs from the notebook protocol')
    require(manifest['img'] == [300, 300], 'Unexpected input size')
    require(bool(manifest['gpu_names']), 'Training did not record a GPU')
    for part, expected in split_summary['sha256'].items():
        require(sha256(SPLIT / f'{part}.csv') == expected, f'Local {part} mismatch')
        require(sha256(run_dir / f'{part}.csv') == expected, f'Colab {part} mismatch')
    fields = ['image_id', 'dx', 'label']
    val = pd.read_csv(SPLIT / 'val.csv')[fields]
    test = pd.read_csv(SPLIT / 'test.csv')[fields]
    scores = pd.read_csv(run_dir / 'val_scores.csv', float_precision='round_trip')
    require(val.equals(scores[fields]), 'Colab validation rows are not aligned')
    lock = json.loads((MEL4 / 'locked_operating_points.json').read_text(encoding='utf-8'))
    baseline_path = MEL4 / 'skin_model_experiment.keras'
    require(sha256(baseline_path) == lock['checkpoint_sha256']['experiment'], 'MEL 4 checkpoint mismatch')
    baseline_val = pd.read_csv(MEL4 / 'val_scores.csv', float_precision='round_trip')
    require(val.equals(baseline_val[fields]), 'MEL 4 validation rows are not aligned')
    require(np.allclose(scores.mel4_score, baseline_val.experiment, rtol=0, atol=1e-15),
            'MEL 4 validation scores are not the committed reference')
    baseline_test = pd.read_csv(MEL4 / 'test_scores.csv', float_precision='round_trip')
    require(test.equals(baseline_test[fields]), 'MEL 4 test rows are not aligned')
    baseline_threshold = float(lock['val']['experiment']['threshold'])
    baseline_decisions = baseline_test.experiment.to_numpy() >= baseline_threshold
    evaluations = {
        'mel4': {'threshold': baseline_threshold, 'test': stats(test, baseline_decisions)},
    }
    comparison = test.copy()
    comparison['mel4_score'] = baseline_test.experiment
    comparison['mel4_fired'] = baseline_decisions
    for branch, col in [('branch_a', 'branch_a_score'), ('branch_b', 'branch_b_overall')]:
        print(f'Auditing {branch}', flush=True)
        path = run_dir / f'{branch}.keras'
        require(sha256(path) == manifest['checkpoint_sha256'][branch], f'{branch} checkpoint mismatch')
        values = scores[col].to_numpy(dtype=np.float32).astype(np.float64)
        require(np.isfinite(values).all() and np.min(values) >= 0 and np.max(values) <= 1.000001,
                f'{branch} validation scores outside expected range')
        if branch == 'branch_b':
            columns = [f'branch_b_p_{dx}' for dx in CLASSES]
            probabilities = scores[columns].to_numpy(dtype=np.float32)
            summed = probabilities[:, 0] + probabilities[:, 1] + probabilities[:, 2]
            require(np.array_equal(values, summed), 'Branch B overall score is not the sum of three class scores')
            require(np.allclose(probabilities.sum(axis=1), 1, rtol=0, atol=1e-6), 'Invalid softmax rows')
        selected = select_threshold(values, val.dx, val.label)
        record = manifest['rows'][branch]
        require(bool(selected) == bool(record['passed']), f'{branch} admissibility differs from Colab')
        status = 'both validation constraints met'
        if selected is None:
            status = 'exploratory: FP cap met, BCC+AKIEC validation floor missed'
            selected = select_threshold(values, val.dx, val.label, bcc_akiec_min=0)
        if selected is None:
            evaluations[branch] = {'status': 'no threshold met the validation FP cap'}
            continue
        threshold, mel, fp, other_found = selected
        if record['passed']:
            require((threshold, mel, fp, other_found) == (
                record['threshold'], record['mel_found'], record['fp'], record['bcc_akiec']),
                f'{branch} validation threshold or counts differ from Colab')
        val_cpu = predict(val, path, tuple(manifest['img']), branch == 'branch_b')
        on_colab = values >= threshold
        on_cpu = val_cpu >= threshold
        test_scores = predict(test, path, tuple(manifest['img']), branch == 'branch_b')
        decisions = test_scores >= threshold
        evaluations[branch] = {
            'status': status, 'threshold': float(threshold), 'validation_colab': stats(val, on_colab),
            'validation_cpu': stats(val, on_cpu),
            'validation_max_score_difference': float(np.max(np.abs(val_cpu - values))),
            'validation_decision_disagreements': val.image_id[on_colab != on_cpu].tolist(),
            'test': stats(test, decisions),
            'test_mel_gained': test.image_id[test.dx.eq('mel') & decisions & ~baseline_decisions].tolist(),
            'test_mel_lost': test.image_id[test.dx.eq('mel') & ~decisions & baseline_decisions].tolist(),
        }
        comparison[f'{branch}_score'] = test_scores
        comparison[f'{branch}_fired'] = decisions
        tf.keras.backend.clear_session()
    report = {'run_id': manifest['run_id'], 'test_set': 'previously used HAM10000 grouped v2',
              'validation_goal_met': manifest['validation_goal_met'], 'models': evaluations}
    (run_dir / 'audit.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    comparison.to_csv(run_dir / 'test_scores_audit.csv', index=False)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_dir', type=Path, help='Extracted Colab artifact directory')
    result = compare(parser.parse_args().run_dir)
    for name, row in result['models'].items():
        if 'test' in row:
            print(name, 'MEL missed:', row['test']['mel_missed'], 'false signals:', row['test']['false_signals'])
        else:
            print(name, row['status'])
