# -*- coding: utf-8 -*-
"""Распаковка PAD-UFES-20: внешний ZIP -> 3 вложенных ZIP -> PNG."""
import os
import zipfile

BASE = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', 'data', 'pad_ufes_20'))
OUTER = os.path.join(BASE, 'pad_ufes_20_all.zip')
IMAGES = os.path.join(BASE, 'images')
os.makedirs(IMAGES, exist_ok=True)

outer = zipfile.ZipFile(OUTER)
print('Внешний ZIP:', outer.namelist())

# 1) извлекаем metadata.csv и вложенные zip во временную область
tmp = os.path.join(BASE, '_tmp_zip')
os.makedirs(tmp, exist_ok=True)
outer.extractall(tmp)
outer.close()

# 2) извлекаем каждый вложенный zip в images/
for part in ('imgs_part_1.zip', 'imgs_part_2.zip', 'imgs_part_3.zip'):
    inner_path = os.path.join(tmp, 'images', part)
    with zipfile.ZipFile(inner_path) as z:
        names = z.namelist()
        print(part, '->', len(names), 'PNG')
        for n in names:
            base = os.path.basename(n)
            if base:
                with z.open(n) as src, open(os.path.join(IMAGES, base), 'wb') as dst:
                    dst.write(src.read())

# 3) metadata.csv уже есть, но сверим
meta = os.path.join(tmp, 'metadata.csv')
if os.path.exists(meta):
    import shutil
    shutil.copy(meta, os.path.join(BASE, 'metadata.csv'))

# 4) очистка временной области
import shutil
shutil.rmtree(tmp, ignore_errors=True)

n_png = len([f for f in os.listdir(IMAGES) if f.endswith('.png')])
print('EXTRACT_DONE, PNG в images/:', n_png)
