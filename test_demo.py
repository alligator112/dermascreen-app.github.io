"""Exercise the upload routes without collecting any personal images."""

import io
import json
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

import app as product


ROOT = Path(__file__).resolve().parent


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

    def test_both_styles_render_upload_without_gallery(self):
        for style in ('light', 'ink'):
            response = self.client.get(f'/?style={style}')
            html = response.get_data(as_text=True)
            self.assertIn(f'data-style="{style}"', html)
            self.assertIn('name="photo"', html)
            self.assertIn('id="abcde"', html)
            self.assertNotIn('/examples/', html)
            self.assertNotIn('учебн', html.lower())

    def test_phone_type_shows_photo_without_running_model(self):
        with patch.object(product, 'score_photo', side_effect=AssertionError('Unexpected model call')):
            response = self.upload(image_bytes(), style='ink')
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers['Cache-Control'], 'no-store')
        html = response.get_data(as_text=True)
        self.assertIn('data-style="ink"', html)
        self.assertIn('data:image/jpeg;base64,', html)
        self.assertIn('Оценка доступна только для снимков через дерматоскоп', html)
        self.assertIn('Когда стоит обратиться к дерматологу', html)
        self.assertIn('id="abcde"', html)
        self.assertNotIn('Балл модели', html)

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

    def test_existing_checkpoint_scores_uploaded_dermoscopy(self):
        known = json.loads((ROOT / 'demo_examples.json').read_text(encoding='utf-8'))['examples']
        for item in known:
            with self.subTest(image=item['image_id']):
                path = ROOT / 'data' / 'images' / f"{item['image_id']}.jpg"
                with path.open('rb') as photo:
                    response = self.upload(photo, capture='dermoscopy', name=path.name)
                self.assertEqual(response.status_code, 200)
                html = response.get_data(as_text=True)
                expected = (
                    'Запишитесь к дерматологу' if item['expected_fired']
                    else 'Когда стоит обратиться к дерматологу'
                )
                self.assertIn(f'<h1 id="result-title">{expected}</h1>', html)
                self.assertIn('<details class="analysis-details">', html)
                self.assertIn('id="abcde"', html)
                if not item['expected_fired']:
                    self.assertIn('Модель может пропустить меланому', html)
                self.assertIn(f"{item['expected_score']:.3f}".replace('.', ','), html)

    def test_unavailable_model_shows_error(self):
        with patch.object(product, 'get_model', side_effect=FileNotFoundError):
            with self.assertLogs(product.app.logger, level='ERROR'):
                response = self.upload(image_bytes(), capture='dermoscopy')
        self.assertEqual(response.status_code, 503)
        self.assertIn('Анализ сейчас недоступен', response.get_data(as_text=True))


if __name__ == '__main__':
    unittest.main(verbosity=2)
