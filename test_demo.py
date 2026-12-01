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

    def assertNoModelWord(self, html):
        self.assertNotIn('модел', html.lower(), 'в интерфейсе не должно быть слова «модель»')

    def test_both_styles_render_upload_without_gallery(self):
        for style in ('light', 'ink'):
            response = self.client.get(f'/?style={style}')
            html = response.get_data(as_text=True)
            self.assertIn(f'data-style="{style}"', html)
            self.assertIn('name="photo"', html)
            self.assertIn('id="abcde"', html)
            self.assertIn('Проверьте родинку по фото', html)
            self.assertIn('Снимите один участок крупно', html)
            self.assertIn('Автоматический анализ может ошибаться', html)
            self.assertNotIn('Балл анализа', html)
            self.assertNoModelWord(html)

    def test_photo_type_runs_phone_analysis(self):
        response = self.upload_example('mel-phone.jpg', 'photo')
        self.assertEqual(response.status_code, 200)
        html = response.get_data(as_text=True)
        self.assertIn('Покажите этот участок кожи дерматологу', html)
        self.assertIn('Запишитесь на очный осмотр и покажите врачу этот снимок', html)
        self.assertIn('<details class="analysis-details">', html)
        self.assertNotIn('<details class="analysis-details" open', html)
        self.assertIn('Балл анализа', html)
        self.assertIn('Порог предупреждения', html)
        self.assertIn('Балл анализа не показывает вероятность заболевания', html)
        self.assertIn('Точность на домашних снимках ещё не проверена', html)
        self.assertIn('id="abcde"', html)
        self.assertNoModelWord(html)

    def test_photo_type_calm_case(self):
        response = self.upload_example('nev-phone.jpg', 'photo')
        self.assertEqual(response.status_code, 200)
        html = response.get_data(as_text=True)
        self.assertIn('Когда стоит показать родинку врачу', html)
        self.assertIn('По результату анализа исключить рак кожи нельзя', html)
        for forbidden in ('Явных признаков', '1–3 месяца', 'Понаблюдайте'):
            self.assertNotIn(forbidden, html)
        self.assertNoModelWord(html)

    def test_dermoscopy_runs_locked_analysis(self):
        response = self.upload_example('mel-dermoscopy.jpg', 'dermoscopy')
        self.assertEqual(response.status_code, 200)
        html = response.get_data(as_text=True)
        self.assertIn('Покажите родинку дерматологу', html)
        self.assertIn('Балл анализа', html)
        self.assertIn('Порог предупреждения', html)
        self.assertIn('Этот режим проверяли на снимках через дерматоскоп', html)
        self.assertNotIn('другие раки кожи', html)
        self.assertNoModelWord(html)

    def test_heic_is_rejected_with_hint(self):
        response = self.upload(io.BytesIO(b'\x00\x00\x00\x18ftypheic'), name='photo.heic')
        self.assertEqual(response.status_code, 400)
        html = response.get_data(as_text=True)
        self.assertIn('HEIC', html)
        self.assertIn('JPEG', html)
        self.assertNoModelWord(html)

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

    def test_unavailable_analyzer_shows_error(self):
        for capture in ('dermoscopy', 'photo'):
            with self.subTest(capture=capture):
                with patch.object(product, 'get_analyzer', side_effect=FileNotFoundError):
                    with self.assertLogs(product.app.logger, level='ERROR'):
                        response = self.upload(image_bytes(), capture=capture)
                self.assertEqual(response.status_code, 503)
                html = response.get_data(as_text=True)
                self.assertIn('Анализ сейчас недоступен', html)
                self.assertNoModelWord(html)


if __name__ == '__main__':
    unittest.main(verbosity=2)
