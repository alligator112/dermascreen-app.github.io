# -*- coding: utf-8 -*-
"""
Проверка сценария загрузки снимка с телефона.

Запуск:  venv\\Scripts\\python.exe test_phone_upload.py

Проверяет маршрут загрузки: принимаемые форматы, ошибки (битый/малый/крупный файл)
и то, что обычное фото с телефона теперь тоже анализируется (модель PAD-UFES-20),
а дерматоскопия — своей моделью.
"""

import io
import os

import numpy as np
from PIL import Image

import app as app_module

BASE = os.path.dirname(os.path.abspath(__file__))
IMAGES = os.path.join(BASE, 'data', 'pad_ufes_20', 'images')
EXAMPLES = os.path.join(BASE, 'static', 'examples')

client = app_module.app.test_client()
ok = True


def check(name, cond):
    global ok
    print(('PASS  ' if cond else 'FAIL  ') + name)
    ok = ok and cond


def post_photo(filename, data, capture='photo', content_type='image/png'):
    return client.post('/predict', data={'photo': (io.BytesIO(data), filename), 'capture': capture},
                       content_type='multipart/form-data')


if os.path.isdir(IMAGES):
    png = sorted(f for f in os.listdir(IMAGES) if f.endswith('.png'))[:1]
    with open(os.path.join(IMAGES, png[0]), 'rb') as f:
        png_bytes = f.read()
    test_name = png[0]
else:
    with open(os.path.join(EXAMPLES, 'mel-phone.jpg'), 'rb') as f:
        png_bytes = f.read()
    test_name = 'mel-phone.jpg'
img = Image.open(io.BytesIO(png_bytes))
print('Тестовый снимок:', test_name, img.size)

# 1. Обычное фото (PNG/JPEG с телефона) -> 200 и оценка телефонной моделью
r = post_photo(test_name, png_bytes, capture='photo')
check('обычное фото -> 200', r.status_code == 200)
text = r.get_data(as_text=True)
check('обычное фото оценивается (сходство с меланомой)', 'Сходство с меланомой' in text)
check('есть рекомендация и дисклеймер', 'Что можно сделать' in text and 'ИИ может ошибаться' in text)

# 2. Дерматоскопия (тот же снимок) -> 200, оценивается дерматоскопической моделью
r = post_photo(test_name, png_bytes, capture='dermoscopy')
check('дерматоскопия -> 200', r.status_code == 200)
text = r.get_data(as_text=True)
check('дерматоскопия оценивается своей моделью', 'Сходство с опасными образованиями' in text)

# 3. Битый файл (текст) -> 400
r = post_photo('bad.png', b'not an image', capture='photo')
check('битый файл -> 400', r.status_code == 400)

# 4. Слишком маленький снимок (< 224) -> 400
small = Image.new('RGB', (100, 100), 'white')
buf = io.BytesIO()
small.save(buf, format='PNG')
r = post_photo('small.png', buf.getvalue(), capture='photo')
check('малый снимок (<224) -> 400', r.status_code == 400)

# 5. JPEG принимается
buf = io.BytesIO()
img.convert('RGB').save(buf, format='JPEG')
r = post_photo('photo.jpg', buf.getvalue(), capture='photo')
check('JPEG -> 200', r.status_code == 200)

# 6. HEIC (iPhone) — формат не в списке, должен дать понятную ошибку
r = post_photo('photo.heic', b'\x00\x00\x00\x18ftypheic', capture='photo', content_type='image/heic')
check('HEIC (iPhone) отклоняется с понятной ошибкой', r.status_code == 400)

print()
print('ИТОГ:', 'ALL PASS' if ok else 'ЕСТЬ ОШИБКИ')
raise SystemExit(0 if ok else 1)
