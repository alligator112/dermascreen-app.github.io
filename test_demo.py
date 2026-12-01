"""Проверка маршрутов Flask-приложения на тестовых снимках (без личных фото)."""

import io
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

import app as product


ROOT = Path(__file__).resolve().parent
EXAMPLES = ROOT / 'static' / 'examples'


def image_bytes(format='PNG', size=(320, 240)):
    data = io.BytesIO()
    Image.new('RGB', size, '#aaa').save(data, format=format)
    data.seek(0)
    return data


class UploadTest(unittest.TestCase):
    def setUp(self):
        self.client = product.app.test_client()

    def upload(self, data, *, capture='photo', style='light', name='image.png'):
        return self.client.post('/predict', data={'photo': (data, name), 'capture': capture, 'style': style})

    def upload_example(self, filename, capture):
        with (EXAMPLES / filename).open('rb') as photo:
            return self.upload(photo, capture=capture, name=filename)

    def test_both_styles_render_upload_without_gallery(self):
        for style in ('light', 'ink'):
            response = self.client.get(f'/?style={style}')
            html = response.get_data(as_text=True)
            self.assertIn(f'data-style="{style}"', html)
            self.assertIn('name="photo"', html)
            self.assertIn('id="abcde"', html)
            self.assertIn('Проверьте родинку по фото', html)
            self.assertIn('ИИ может ошибаться', html)
            self.assertNotIn('Балл модели', html)

    def test_photo_type_runs_phone_model(self):
        response = self.upload_example('mel-phone.jpg', 'photo')
        self.assertEqual(response.status_code, 200)
        html = response.get_data(as_text=True)
        self.assertIn('Модель отметила снимок', html)
        self.assertIn('Сходство с меланомой', html)
        self.assertIn('Сходство с другими раками кожи', html)
        self.assertIn('Что можно сделать', html)
        self.assertIn('ИИ может ошибаться', html)
        self.assertNotIn('Оценка доступна только для снимков через дерматоскоп', html)

    def test_photo_type_calm_case(self):
        response = self.upload_example('nev-phone.jpg', 'photo')
        self.assertEqual(response.status_code, 200)
        html = response.get_data(as_text=True)
        self.assertIn('Модель не отметила снимок', html)
        self.assertIn('Явных признаков рака кожи не найдено', html)

    def test_dermoscopy_runs_locked_model(self):
        response = self.upload_example('mel-dermoscopy.jpg', 'dermoscopy')
        self.assertEqual(response.status_code, 200)
        html = response.get_data(as_text=True)
        self.assertIn('Модель отметила снимок', html)
        self.assertIn('Сходство с опасными образованиями', html)
        self.assertNotIn('Сходство с другими раками кожи', html)

    def test_valid_photo_formats(self):
        for format in ('JPEG', 'PNG', 'WEBP'):
            with self.subTest(format=format):
                self.assertEqual(self.upload(image_bytes(format)).status_code, 200)

    def test_malformed_and_small_files(self):
        response = self.upload(io.BytesIO(b'plain text pretending to be an image'))
        self.assertEqual(response.status_code, 400)
        self.assertIn('Снимок не открылся', response.get_data(as_text=True))
        self.assertEqual(self.upload(image_bytes(size=(50, 50))).status_code, 400)

    def test_missing_file_and_invalid_type(self):
        self.assertEqual(self.client.post('/predict', data={}).status_code, 400)
        self.assertEqual(self.upload(image_bytes(), capture='unsupported').status_code, 400)

    def test_oversized_file(self):
        response = self.upload(io.BytesIO(b'\0' * (product.MAX_PHOTO_BYTES + 128 * 1024)))
        self.assertEqual(response.status_code, 413)

    def test_unavailable_model_shows_error(self):
        for capture in ('dermoscopy', 'photo'):
            with self.subTest(capture=capture):
                with patch.object(product, 'get_model', side_effect=FileNotFoundError):
                    with self.assertLogs(product.app.logger, level='ERROR'):
                        response = self.upload(image_bytes(), capture=capture)
                self.assertEqual(response.status_code, 503)
                self.assertIn('Анализ сейчас недоступен', response.get_data(as_text=True))


if __name__ == '__main__':
    unittest.main(verbosity=2)
