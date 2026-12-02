# -*- coding: utf-8 -*-
"""
Дымовой тест сгенерированного ноутбука без Colab.

Исполняет ячейки DermaScreen_Phone_Carcinoma_Colab.ipynb локально: подменяет
Google Drive/Colab и GPU, пропускает ячейку скачивания архива (снимки берёт
из проекта), выполняет ячейку технической проверки (1 эпоха, 20 снимков, оба
варианта) и запись конфигурации.

Запуск:  venv\\Scripts\\python.exe experiments/phone/smoke_carcinoma_notebook.py
"""

import json
import os
import subprocess
import sys
import types

BASE = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
NB = os.path.join(os.path.dirname(__file__), 'DermaScreen_Phone_Carcinoma_Colab.ipynb')
WORK = os.path.join(BASE, 'model', 'experiments', 'phone_carcinoma_v1', 'smoke')
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')

ok = True


def check(name, cond, detail=''):
    global ok
    print(('PASS  ' if cond else 'FAIL  ') + name + (' :: ' + str(detail) if detail else ''))
    ok = ok and bool(cond)


def install_stubs():
    google = types.ModuleType('google')
    colab = types.ModuleType('google.colab')
    drive = types.ModuleType('google.colab.drive')
    files = types.ModuleType('google.colab.files')
    drive.mount = lambda *a, **k: print('[stub] drive.mount')
    files.upload = lambda *a, **k: {}
    files.download = lambda *a, **k: print('[stub] files.download')
    colab.drive, colab.files = drive, files
    google.colab = colab
    sys.modules.update({'google': google, 'google.colab': colab,
                        'google.colab.drive': drive, 'google.colab.files': files})


def pick(cells, marker, exclude=None):
    for c in cells:
        src = ''.join(c['source'])
        if marker in src and (exclude is None or exclude not in src):
            return src
    raise KeyError(f'нет ячейки с {marker!r}')


def main():
    def forbidden(*a, **k):
        raise RuntimeError('Скачивание архива в дымовом тесте запрещено.')
    subprocess.run = forbidden

    import tensorflow as tf
    fake_device = types.SimpleNamespace(device_type='CPU', name='/device:CPU:0', memory_limit=None)
    tf.config.list_physical_devices = lambda *a, **k: [fake_device]

    install_stubs()
    os.makedirs(WORK, exist_ok=True)
    nb = json.load(open(NB, encoding='utf-8'))
    cells = [c for c in nb['cells'] if c['cell_type'] == 'code']
    print('Код-ячеек:', len(cells))

    ns = {'__name__': 'notebook'}
    exec(compile(pick(cells, 'drive.mount'), '<setup>', 'exec'), ns)
    from pathlib import Path
    root = Path(WORK)
    for name in ('ROOT', 'CKPT', 'OUT'):
        pass
    ns['ROOT'] = root
    ns['CKPT'] = root / 'checkpoints'
    ns['OUT'] = root / 'run_output'
    ns['CKPT'].mkdir(parents=True, exist_ok=True)
    ns['OUT'].mkdir(parents=True, exist_ok=True)

    exec(compile(pick(cells, 'COMPRESSED ='), '<data>', 'exec'), ns)
    check('данные и базовые метрики загружены', 'manifest' in ns and len(ns['manifest']) == 2271)

    # ячейку IMAGES (скачивание) пропускаем: снимки уже в проекте
    assert 'IMAGES = ROOT' in pick(cells, 'IMAGES = ROOT')
    ns['manifest']['path'] = ns['manifest']['img_id'].apply(
        lambda i: os.path.join(BASE, 'data', 'pad_ufes_20', 'images', i))
    check('снимки найдены локально без скачивания',
          bool(ns['manifest']['path'].apply(os.path.exists).all()))

    exec(compile(pick(cells, 'DX_ORDER'), '<branches>', 'exec'), ns)
    exec(compile(pick(cells, 'def fold_splits'), '<helpers>', 'exec'), ns)
    exec(compile(pick(cells, 'def run_experiment'), '<run>', 'exec'), ns)
    check('функции ноутбука определены',
          all(k in ns for k in ('fold_splits', 'train_stage', 'run_experiment', 'latest_checkpoint')))

    # технический прогон сначала — создаёт CSV с реальными баллами
    exec(compile(pick(cells, 'TECH_CKPT'), '<tech>', 'exec'), ns)
    tech = root / 'tech_check'
    ck = sorted((tech / 'checkpoints').rglob('epoch-*.keras'))
    check('чекпойнты обоих вариантов созданы',
          len([p for p in ck if 'multiclass' in str(p).replace('\\', '/')]) >= 2
          and len([p for p in ck if 'dualhead' in str(p).replace('\\', '/')]) >= 2, len(ck))
    outs = sorted((tech / 'run_output').glob('*.csv'))
    check('записаны CSV (2 варианта × inner_val/test)', len(outs) == 4
          and any('multiclass' in p.name for p in outs)
          and any('dualhead' in p.name for p in outs), [p.name for p in outs])
    import pandas as pd
    df = pd.read_csv(outs[0])
    check('CSV: два балла и идентификаторы',
          {'img_id', 'lesion_key', 'group', 'diagnostic', 'fold', 'mel_score',
           'cancer_score'} <= set(df.columns), list(df.columns))

    # ячейка порогов на реальных inner_val CSV (без тега, как при полном прогоне)
    import shutil
    out2 = root / 'run_output'
    out2.mkdir(exist_ok=True)
    for v in ('multiclass', 'dualhead'):
        shutil.copy(tech / 'run_output' / f'{v}_tech_fold_0_inner_val.csv',
                    out2 / f'{v}_fold_0_inner_val.csv')
    ns['OUT'] = out2
    exec(compile(pick(cells, 'thresholds = {}'), '<thresholds>', 'exec'), ns)
    th = json.loads((out2 / 'thresholds.json').read_text(encoding='utf-8'))
    check('ячейка порогов: 2 варианта × 1 фолд',
          len(th) == 2 and 'multiclass_fold_0' in th and 'dualhead_fold_0' in th, list(th))
    check('ячейка порогов: main и alt_10pct валидны',
          all(th[k]['main']['valid'] and th[k]['alt_10pct']['valid'] for k in th))
    check('ячейка порогов: BCC и SCC раздельно',
          all('bcc_found' in th[k]['main'] and 'scc_found' in th[k]['main'] for k in th))

    exec(compile(pick(cells, 'config = {'), '<config>', 'exec'), ns)
    check('config.json записан', (ns['OUT'] / 'config.json').exists())
    cfg = json.loads((ns['OUT'] / 'config.json').read_text(encoding='utf-8'))
    check('конфигурация: варианты и лимит FP',
          cfg['variants'] == ['multiclass', 'dualhead']
          and abs(cfg['fp_limit_frac'] - 27 / 477) < 1e-12)
    check('конфигурация: вторая рабочая точка 10% зафиксирована',
          abs(cfg['fp_limit_frac_alt'] - 0.10) < 1e-12)

    print('\nИТОГ:', 'ALL PASS' if ok else 'ЕСТЬ ОШИБКИ')
    raise SystemExit(0 if ok else 1)


if __name__ == '__main__':
    main()
