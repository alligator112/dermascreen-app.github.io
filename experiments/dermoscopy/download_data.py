# -*- coding: utf-8 -*-
"""
Скачивание изображений HAM10000 с зеркала Hugging Face
(полный датасет: HAM10000_images_part_1 + HAM10000_images_part_2).

Используется huggingface_hub (snapshot_download) — скачивает в несколько
потоков, с докачкой при обрыве.
"""
from pathlib import Path
from time import perf_counter

from huggingface_hub import snapshot_download


def main():
    destination = Path(__file__).resolve().parents[2] / 'data' / 'ham10000'
    start = perf_counter()
    snapshot_download(
        repo_id='ShiroOnigami23/skin-cancer-ham10000-dataset',
        repo_type='dataset',
        local_dir=destination,
        allow_patterns=[
            'HAM10000_images_part_1/*.jpg',
            'HAM10000_images_part_2/*.jpg',
            'HAM10000_metadata.csv',
        ],
        max_workers=16,
    )
    print(f'Данные в {destination}, скачивание заняло {perf_counter() - start:.1f} с.')


if __name__ == '__main__':
    main()
