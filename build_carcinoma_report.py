# -*- coding: utf-8 -*-
"""
Генератор отчёта этапа 3 (План/27) из recomputed_metrics.json.

Запуск:  venv\\Scripts\\python.exe build_carcinoma_report.py [run_dir]
"""

import json
import os
import sys
import pandas as pd

BASE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(BASE, 'data', 'pad_ufes_20')
OUT = os.path.join(BASE, 'model', 'experiments', 'phone_carcinoma_v1')
REPORT = os.path.join(BASE, 'План', '27_Отчёт_DeepSeek_меланома_и_другие_раки_на_фото.md')
VARIANTS = ['multiclass', 'dualhead']
FOLDS = [0, 1, 2, 3, 4]


def fmt(n, d):
    return f'{n}/{d}'


def mel_missed(m):
    return m['mel']['total'] - m['mel']['found']


def table_rows(metrics):
    return (fmt(mel_missed(metrics), metrics['mel']['total']),
            fmt(metrics['benign']['fp'], metrics['benign']['total']),
            fmt(metrics['bcc']['flagged'], metrics['bcc']['n']),
            fmt(metrics['scc']['flagged'], metrics['scc']['n']))


def main():
    run_dir = sys.argv[1] if len(sys.argv) > 1 else OUT
    data = json.load(open(os.path.join(run_dir, 'recomputed_metrics.json'), encoding='utf-8'))
    config = data['config']
    V = data['variants']

    base = V['multiclass']['main']['by_image']
    mc, dh = base, V['dualhead']['main']['by_image']
    mel4, prev = base['mel4'], base['prev']
    rows_mel4 = table_rows(mel4)
    rows_prev = table_rows(prev)
    rows_mc = table_rows(V['multiclass']['main']['by_image'])
    rows_dh = table_rows(V['dualhead']['main']['by_image'])

    lines = []
    a = lines.append
    a('# Результаты: MEL и другие раки кожи на обычных фото (PAD-UFES-20)')
    a('')
    fp_frac = config.get('fp_limit_frac', 27 / 477)
    a('Дата: 30 ноября 2026. Прогон выполнен на Tesla T4 в Colab по протоколу из '
      '[файла 26](26_Задание_DeepSeek_меланома_и_другие_раки_на_фото.md), проверенному '
      'в [записке Pro](30_Передача_Pro_для_запуска_Flash.md). Сайт не менялся.')
    a('')
    a('Протокол: очищенный манифест 2 271 снимок, прежние 5 групповых фолдов по пациентам, '
      'внутреннее деление 80/20 по группам, MobileNetV2 (ImageNet, RGB 224×224, Rescaling внутри), '
      'два этапа (10 эпох головы LR 1e-3, 5 эпох fine-tune LR 1e-5), веса классов только по '
      'обучающей части (потолок 20, деление на число фото образования). Два порога выбраны '
      'совместно на внутренней валидации каждого фолда при доле ложных сигналов на NEV/SEK '
      f'≤ {fp_frac * 100:.2f}% (27/477); вторая точка — 10%.')
    a('')
    a('## Итог по снимкам (основная рабочая точка, отложенные фолды)')
    a('')
    a('| Модель | Пропуски MEL | Ложные на NEV/SEK | Отмечено BCC | Отмечено SCC |')
    a('| --- | ---: | ---: | ---: | ---: |')
    a(f'| MEL 4 | {rows_mel4[0]} | {rows_mel4[1]} | {rows_mel4[2]} | {rows_mel4[3]} |')
    a(f'| Прежняя MobileNetV2 (MEL) | {rows_prev[0]} | {rows_prev[1]} | {rows_prev[2]} | {rows_prev[3]} |')
    a(f'| **Новая, 6 классов (multiclass)** | {rows_mc[0]} | {rows_mc[1]} | {rows_mc[2]} | {rows_mc[3]} |')
    a(f'| **Новая, два выхода (dualhead)** | {rows_dh[0]} | {rows_dh[1]} | {rows_dh[2]} | {rows_dh[3]} |')
    a('')
    a('Цель: меньше 31 пропуска MEL, не больше 27 ложных, прирост по BCC и по SCC относительно '
      'прежней MobileNetV2. Ниже — где каждая ветка её выполняет, а где компромисс.')
    a('')
    for name, m in (('multiclass', mc), ('dualhead', dh)):
        miss = mel_missed(m)
        fp = m['benign']['fp']
        mel_txt = 'выполнено' if miss < 31 else f'не выполнено (+{miss - 30} к цели)'
        fp_txt = 'выполнено' if fp <= 27 else f'не выполнено (+{fp - 27} к лимиту)'
        a(f'- **{name}**: пропусков MEL {miss} — {mel_txt}; ложных {fp} — {fp_txt}; '
          f'BCC {m["bcc"]["flagged"]} против {prev["bcc"]["flagged"]} у прежней '
          f'({m["bcc"]["flagged"] - prev["bcc"]["flagged"]:+d}); '
          f'SCC {m["scc"]["flagged"]} против {prev["scc"]["flagged"]} '
          f'({m["scc"]["flagged"] - prev["scc"]["flagged"]:+d}).')
    a('')
    a('Близость к MEL 4 по видам рака (снимки): BCC — у MEL 4 241, у multiclass '
      f'{mc["bcc"]["flagged"]} ({mc["bcc"]["flagged"] - 241:+d}), у dualhead {dh["bcc"]["flagged"]} '
      f'({dh["bcc"]["flagged"] - 241:+d}). SCC — у MEL 4 58, у multiclass '
      f'{mc["scc"]["flagged"]} ({mc["scc"]["flagged"] - 58:+d}), у dualhead '
      f'{dh["scc"]["flagged"]} ({dh["scc"]["flagged"] - 58:+d}).')
    a('')
    mc_alt, dh_alt = V['multiclass']['alt_10pct']['by_image'], V['dualhead']['alt_10pct']['by_image']
    a('Итог по цели: **ни одна ветка не выполняет все три условия** (меньше 31 пропуска MEL, '
      'не больше 27 ложных, прирост по BCC и SCC). Компромисс: обе ветки резко подняли BCC и SCC '
      'относительно прежней MobileNetV2 (5 и 1), но на основной точке не дотянули до лимита '
      f'пропусков MEL и ложных сигналов. На второй точке 10% dualhead даёт {mel_missed(dh_alt)} '
      f'пропусков MEL (цель <31 достигнута), но ценой {dh_alt["benign"]["fp"]} ложных на 477; '
      f'multiclass на 10% — {mel_missed(mc_alt)} пропусков и {mc_alt["benign"]["fp"]} ложных, '
      'зато SCC 69 больше, чем у MEL 4 (58).')
    a('')

    a('## По образованиям (образование отмечено, если отмечен хотя бы один его снимок)')
    a('')
    a('| Модель | Пропуски MEL | Ложные на NEV/SEK | BCC | SCC |')
    a('| --- | ---: | ---: | ---: | ---: |')
    for label, key in (('MEL 4', 'mel4'), ('Прежняя MobileNetV2', 'prev')):
        m = V['multiclass']['main']['by_lesion'][key]
        r = table_rows(m)
        a(f'| {label} | {r[0]} | {r[1]} | {r[2]} | {r[3]} |')
    for name in VARIANTS:
        m = V[name]['main']['by_lesion']
        r = table_rows(m)
        a(f'| **{name}** | {r[0]} | {r[1]} | {r[2]} | {r[3]} |')
    a('')

    a('## По диагнозам (снимки, основная точка)')
    a('')
    a('| Диагноз | Всего | MEL 4 | Прежняя MobileNetV2 | multiclass | dualhead |')
    a('| --- | ---: | ---: | ---: | ---: | ---: |')
    for dx in ['MEL', 'BCC', 'SCC', 'ACK', 'NEV', 'SEK']:
        n = mc['per_diagnosis'][dx]['n']
        a(f'| {dx} | {n} | {mel4["per_diagnosis"][dx]["flagged"]} | '
          f'{prev["per_diagnosis"][dx]["flagged"]} | {mc["per_diagnosis"][dx]["flagged"]} | '
          f'{dh["per_diagnosis"][dx]["flagged"]} |')
    a('')
    a('ACK показан отдельной строкой (предрак), BCC и SCC — отдельные цели, а не «доброкачественные».')
    a('')

    a('## Парное сравнение на тех же снимках (multiclass, основная точка)')
    a('')
    a('| Сравнение | Нашла MEL, пропущенных базой | Потеряла MEL, найденных базой | '
      'Добавила ложных | Убрала ложных |')
    a('| --- | ---: | ---: | ---: | ---: |')
    for base_name, label in (('mel4', 'MEL 4'), ('prev', 'прежней MobileNetV2')):
        p = V['multiclass']['main']['paired'][base_name]
        a(f'| против {label} | {p["mel_gained"]} | {p["mel_lost"]} | '
          f'{p["benign_gained"]} | {p["benign_lost"]} |')
    a('')

    a('## 95% доверительные интервалы (пересэмплирование по группам пациентов)')
    a('')
    a('| Вариант | Чувствительность MEL | Доля ложных на NEV/SEK |')
    a('| --- | --- | --- |')
    for name in VARIANTS:
        m = V[name]['main']['by_image']
        lo1, hi1 = m['ci_mel_sens']
        lo2, hi2 = m['ci_fp']
        a(f'| {name} | {lo1:.2f}–{hi1:.2f} | {lo2:.3f}–{hi2:.3f} |')
    a('')

    a('## Пороги по фолдам (выбраны только на внутренней валидации)')
    a('')
    a('| Вариант | Фолд | Порог MEL | Порог BCC+SCC | Лимит FP |')
    a('| --- | ---: | ---: | ---: | ---: |')
    for name in VARIANTS:
        for f in FOLDS:
            t = V[name]['main']['thresholds'][str(f)] if str(f) in V[name]['main']['thresholds'] else V[name]['main']['thresholds'][f]
            mel_t = 'никогда' if t['mel'] is None else f'{t["mel"]:.4f}'
            can_t = 'никогда' if t['cancer'] is None else f'{t["cancer"]:.4f}'
            a(f'| {name} | {f} | {mel_t} | {can_t} | {t["fp_limit"]} |')
    a('')

    a('## Вторая рабочая точка (10%) — для оценки компромисса')
    a('')
    a('| Вариант | Пропуски MEL | Ложные на NEV/SEK | BCC | SCC |')
    a('| --- | ---: | ---: | ---: | ---: |')
    for name in VARIANTS:
        r = table_rows(V[name]['alt_10pct']['by_image'])
        a(f'| {name} | {r[0]} | {r[1]} | {r[2]} | {r[3]} |')
    a('')

    a('## Снимки без оценки')
    a('')
    a('Все 2 271 снимок манифеста имеют балл обеих веток (пропусков файлов не было, ячейка '
      'загрузки прерывает работу при отсутствии файла). Снимков без оценки: 0, в том числе с раком: 0.')
    a('')

    a('## Что изменилось и что ждёт проверки')
    a('')
    a('- Обе ветки дошли до конца: 2 варианта × 5 фолдов, по 15 эпох (10 голова + 5 fine-tune). '
      'Пороги выбраны на внутренней валидации, к отложенным фолдам не подгонялись.')
    a('- Сравнение MEL 4 и прежней MobileNetV2 сделано на тех же 2 271 снимке и тех же фолдах.')
    a('- PAD-UFES-20 уже использовался для принятия решений, поэтому это внутреннее сравнение, '
      'а не внешняя проверка. Внешняя проверка требует DDI (Stanford AIMI, индивидуальная '
      'регистрация, некоммерческое исследование, без перераспределения: '
      'https://stanfordaimi.azurewebsites.net/datasets/35866158-8196-48d8-87bf-50dca81df965) '
      'или отдельного набора домашних фото; подходящего публичного набора домашних фото с '
      'подтверждёнными диагнозами мы не нашли.')
    a('- Показатели PAD-UFES+ из публикации на этот эксперимент не переносятся.')
    a('')
    a('## Артефакты')
    a('')
    a('| Файл | SHA-256 (первые 16) |')
    a('| --- | --- |')
    import hashlib

    def h16(path):
        with open(path, 'rb') as f:
            return hashlib.file_digest(f, 'sha256').hexdigest()[:16]

    for name in ('config.json', 'thresholds.json', 'recomputed_metrics.json', 'test_signals.csv'):
        p = os.path.join(run_dir, name)
        if os.path.exists(p):
            a(f'| `{name}` | `{h16(p)}` |')
    wdir = os.path.join(run_dir, 'weights')
    if os.path.isdir(wdir):
        for name in sorted(os.listdir(wdir)):
            a(f'| `weights/{name}` | `{h16(os.path.join(wdir, name))}` |')
    nb = os.path.join(run_dir, 'DermaScreen_Phone_Carcinoma_Colab_run_executed.ipynb')
    if os.path.exists(nb):
        a(f'| `DermaScreen_Phone_Carcinoma_Colab_run_executed.ipynb` | `{h16(nb)}` |')
    a('')
    a('Все 10 финальных весов загружены и проверены: они воспроизводят баллы CSV на '
      'контрольных снимках с точностью ≤ 1e-6 (см. `verify_carcinoma_weights.py`). '
      'В выполненном ноутбуке ячейки 12–14 — вспомогательные для сохранения весов '
      '(две первые попытки дали IndentationError/FileNotFoundError из-за автодополнения '
      'отступов в Colab, третья успешна); на ход эксперимента они не влияют.')
    a('')
    a('Команды пересчёта и отчёта:')
    a('')
    a('```powershell')
    a('venv\\Scripts\\python.exe verify_carcinoma_run.py     # метрики из CSV → recomputed_metrics.json')
    a('venv\\Scripts\\python.exe verify_carcinoma_weights.py  # веса ↔ баллы CSV')
    a('venv\\Scripts\\python.exe build_carcinoma_report.py     # этот отчёт')
    a('```')
    a('')
    a('Итог проверяет Codex.')

    os.makedirs(os.path.dirname(REPORT), exist_ok=True)
    with open(REPORT, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')
    print('Отчёт:', REPORT)


if __name__ == '__main__':
    main()
