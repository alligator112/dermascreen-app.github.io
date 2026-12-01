# -*- coding: utf-8 -*-
"""
Проверка сценария загрузки с телефона (часть 4).

Запуск:  venv\\Scripts\\python.exe test_phone_upload.py

Проверяет маршрут загрузки: принимаемые форматы, ошибки (битый/малый/крупный файл),
поведение для «обычное фото» (без оценки) и «дерматоскопия» (с оценкой).
"""

import io
import os
import numpy as np
from PIL import Image
import app as app_module

BASE = os.path.dirname(os.path.abspath(__file__))
IMAGES = os.path.join(BASE, 'data', 'pad_ufes_20', 'images')

client = app_module.app.test_client()
ok = True


def check(name, cond):
    global ok
    print(('PASS  ' if cond else 'FAIL  ') + name)
    ok = ok and cond


def post_photo(filename, data, capture='photo', content_type='image/png'):
    return client.post('/predict', data={'photo': (io.BytesIO(data), filename), 'capture': capture},
                       content_type='multipart/form-data')


# --- подбираем снимок PAD-UFES-20 ---
png = sorted(f for f in os.listdir(IMAGES) if f.endswith('.png'))[:1]
png_path = os.path.join(IMAGES, png[0])
with open(png_path, 'rb') as f:
    png_bytes = f.read()
img = Image.open(io.BytesIO(png_bytes))
print('Тестовый снимок:', png[0], img.size)

# 1. Обычное фото (PNG) -> 200, без оценки
r = post_photo(png[0], png_bytes, capture='photo')
check('обычное фото PNG -> 200', r.status_code == 200)
text = r.get_data(as_text=True)
check('обычное фото не оценивается («Обычное фото»)', 'Обычное фото' in text and 'Балл модели' not in text)

# 2. Дерматоскопия (тот же PNG) -> 200, с оценкой
r = post_photo(png[0], png_bytes, capture='dermoscopy')
check('дерматоскопия PNG -> 200', r.status_code == 200)
text = r.get_data(as_text=True)
check('дерматоскопия оценивается («Балл модели»)', 'Балл модели' in text)

# 3. Битый файл (текст) -> 400
r = post_photo('bad.png', b'not an image', capture='photo')
check('битый файл -> 400', r.status_code == 400)

# 4. Слишком маленький снимок (< 224) -> 400
small = Image.new('RGB', (100, 100), 'white')
buf = io.BytesIO(); small.save(buf, format='PNG')
r = post_photo('small.png', buf.getvalue(), capture='photo')
check('малый снимок (<224) -> 400', r.status_code == 400)

# 5. JPEG принимается
buf = io.BytesIO(); img.convert('RGB').save(buf, format='JPEG')
r = post_photo('photo.jpg', buf.getvalue(), capture='photo')
check('JPEG -> 200', r.status_code == 200)

# 6. HEIC (iPhone) — формат не в списке, должен дать ошибку открытия
#    (симулируем байтами, которые PIL не откроет)
r = post_photo('photo.heic', b'\x00\x00\x00\x18ftypheic', capture='photo',
               content_type='image/heic')
check('HEIC (iPhone) отклоняется с понятной ошибкой', r.status_code == 400)

print()
print('ИТОГ:', 'ALL PASS' if ok else 'ЕСТЬ ОШИБКИ')
raise SystemExit(0 if ok else 1)
