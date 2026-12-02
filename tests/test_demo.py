"""Проверка маршрутов Flask-приложения на тестовых снимках (без личных фото)."""

import io
import unittest
from unittest.mock import patch

from PIL import Image

from flask_app import app as product


PHONE_SCORE = {
    'melanoma': 0.1,
    'other_cancer': 0.1,
    'thresholds': product.PHONE_THRESHOLDS,
}


def image_bytes(format='PNG', size=(320, 240)):
    data = io.BytesIO()
    Image.new('RGB', size, '#aaa').save(data, format=format)
    data.seek(0)
    return data


class UploadTest(unittest.TestCase):
    def setUp(self):
        self.client = product.app.test_client()

    def upload(self, data, *, capture='photo', name='image.png'):
        return self.client.post('/predict', data={'photo': (data, name), 'capture': capture})

    def assertNoModelWord(self, html):
        self.assertNotIn('модел', html.lower(), 'в интерфейсе не должно быть слова «модель»')

    def assertLightOnly(self, html):
        self.assertNotIn('data-style=', html)
        self.assertNotIn('data-theme', html)
        self.assertNotIn('Графит', html)
        self.assertNotIn('name="style"', html)
        self.assertNotIn('?style=', html)

    def test_light_theme_only_upload_page(self):
        for path in ('/', '/?style=ink'):
            with self.subTest(path=path):
                response = self.client.get(path)
                self.assertEqual(response.status_code, 200)
                html = response.get_data(as_text=True)
                self.assertLightOnly(html)
                self.assertIn('name="photo"', html)
                self.assertIn('id="abcde"', html)
                self.assertIn('Проверьте родинку по фото', html)
                self.assertIn('Снимите один участок крупно', html)
                self.assertIn('Автоматический анализ может ошибаться', html)
                self.assertNotIn('Балл анализа', html)
                self.assertNoModelWord(html)

    def test_result_page_has_no_theme_switch(self):
        with patch.object(product, 'score_photo', return_value=PHONE_SCORE):
            response = self.upload(image_bytes())
        self.assertEqual(response.status_code, 200)
        html = response.get_data(as_text=True)
        self.assertLightOnly(html)
        self.assertIn('href="/"', html)
        self.assertIn('Памятка ABCDE', html)
        self.assertNoModelWord(html)

    def test_heic_is_rejected_with_hint(self):
        response = self.upload(io.BytesIO(b'\x00\x00\x00\x18ftypheic'), name='photo.heic')
        self.assertEqual(response.status_code, 400)
        html = response.get_data(as_text=True)
        self.assertIn('HEIC', html)
        self.assertIn('JPEG', html)
        self.assertNoModelWord(html)

    def test_valid_photo_formats(self):
        with patch.object(product, 'score_photo', return_value=PHONE_SCORE):
            for image_format in ('JPEG', 'PNG', 'WEBP'):
                with self.subTest(image_format=image_format):
                    name = f'image.{image_format.lower()}'
                    self.assertEqual(self.upload(image_bytes(image_format), name=name).status_code, 200)

    def test_small_valid_png(self):
        data = image_bytes(size=(224, 224))
        self.assertLess(len(data.getvalue()), 1024)
        with patch.object(product, 'score_photo', return_value=PHONE_SCORE):
            self.assertEqual(self.upload(data).status_code, 200)

    def test_malformed_and_small_files(self):
        response = self.upload(io.BytesIO(b'plain text pretending to be an image'))
        self.assertEqual(response.status_code, 400)
        self.assertIn('Снимок не открылся', response.get_data(as_text=True))
        self.assertEqual(self.upload(image_bytes(size=(50, 50))).status_code, 400)

    def test_missing_file_and_invalid_type(self):
        self.assertEqual(self.client.post('/predict', data={}).status_code, 400)
        self.assertEqual(self.upload(image_bytes(), capture='unsupported').status_code, 400)

    def test_oversized_file(self):
        response = self.client.post(
            '/predict',
            data=b'\0' * (product.MAX_PHOTO_BYTES + 128 * 1024),
            content_type='multipart/form-data; boundary=test',
        )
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
