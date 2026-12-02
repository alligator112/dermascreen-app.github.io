# -*- coding: utf-8 -*-
"""
Прототип проверки качества кадра с телефона (часть 4).

Проверяет: размытие (дисперсия Лапласиана), пересвет и недосвет (доля обрезанных
пикселей). Для «слишком далёкого кадра» и «нельзя выделить одну родинку» нужен
детектор/сегментация образования — в прототипе описаны как следующий шаг.

Запуск:  venv\\Scripts\\python.exe experiments/phone/phone_quality_check.py <путь_к_файлу>
"""

import sys
import numpy as np
from PIL import Image


def quality(image):
    gray = np.asarray(image.convert('L'), dtype=np.float32)
    lap = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=np.float32)

    # размытие: дисперсия Лапласиана (низкая = размыто)
    from numpy import pad
    p = pad(gray, 1, mode='edge')
    var = np.var(p[1:-1, 1:-1] * (-4) + p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:])

    rgb = np.asarray(image.convert('RGB'), dtype=np.uint8)
    white_frac = float((rgb >= 250).all(axis=2).mean())
    black_frac = float((rgb <= 5).all(axis=2).mean())

    issues = []
    if var < 120:
        issues.append('размытие')
    if white_frac > 0.25:
        issues.append('пересвет')
    if black_frac > 0.5:
        issues.append('недосвет/темно')
    return {'laplacian_var': round(float(var), 1),
            'white_fraction': round(white_frac, 4),
            'black_fraction': round(black_frac, 4),
            'issues': issues}


HINTS = {
    'размытие': 'Сфокусируйтесь на родинке: коснитесь её на экране, держите телефон неподвижно и повторите снимок при хорошем свете.',
    'пересвет': 'Слишком ярко. Отойдите от прямого света или уменьшите вспышку и переснимите без бликов.',
    'недосвет/темно': 'Слишком темно. Включите свет или снимите при дневном освещении.',
}


def main():
    if len(sys.argv) < 2:
        print('Укажите путь к файлу: phone_quality_check.py <файл>')
        return 2
    path = sys.argv[1]
    img = Image.open(path)
    q = quality(img)
    print(path, '->', q)
    for issue in q['issues']:
        print('  -', issue, ':', HINTS[issue])
    if not q['issues']:
        print('  Кадр по базовым проверкам приемлем. Полноту выделения одной родинки прототип пока не оценивает.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
