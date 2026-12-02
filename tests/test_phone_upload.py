"""Интеграционные проверки Flask на встроенных примерах и сохранённых весах."""

from pathlib import Path
import unittest

from flask_app import app as product


EXAMPLES = Path(product.app.static_folder) / 'examples'
DERMOSCOPY_READY = product.ANALYZER_PATH.is_file() and (
    product.ANALYZER_DIR / 'locked_operating_points.json'
).is_file()


class ModelUploadTest(unittest.TestCase):
    def setUp(self):
        self.client = product.app.test_client()

    def check_example(self, name, capture, heading):
        with (EXAMPLES / name).open('rb') as photo:
            response = self.client.post('/predict', data={'photo': (photo, name), 'capture': capture})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers['Cache-Control'], 'no-store')
        html = response.get_data(as_text=True)
        self.assertIn(heading, html)
        self.assertIn('<details class="analysis-details">', html)
        self.assertIn('Балл анализа', html)
        self.assertIn('Порог предупреждения', html)
        self.assertIn('id="abcde"', html)
        self.assertNotIn('модел', html.lower())
        return html

    @unittest.skipUnless(product.PHONE_PATH.is_file(), 'Нужны сохранённые веса для обычных снимков')
    def test_phone_warning(self):
        html = self.check_example('mel-phone.jpg', 'photo', 'Покажите этот участок кожи дерматологу')
        self.assertIn('<dd>66%</dd>', html)
        self.assertIn('Запишитесь на очный осмотр и покажите врачу этот снимок', html)
        self.assertIn('Точность на домашних снимках ещё не проверена', html)

    @unittest.skipUnless(product.PHONE_PATH.is_file(), 'Нужны сохранённые веса для обычных снимков')
    def test_phone_calm(self):
        html = self.check_example('nev-phone.jpg', 'photo', 'Когда стоит показать родинку врачу')
        self.assertIn('По результату анализа исключить рак кожи нельзя', html)

    @unittest.skipUnless(DERMOSCOPY_READY, 'Нужны сохранённые веса и порог для дерматоскопии')
    def test_dermoscopy_warning(self):
        html = self.check_example('mel-dermoscopy.jpg', 'dermoscopy', 'Покажите родинку дерматологу')
        self.assertIn('Этот режим проверяли на снимках через дерматоскоп', html)
        self.assertNotIn('другие раки кожи', html)

    @unittest.skipUnless(DERMOSCOPY_READY, 'Нужны сохранённые веса и порог для дерматоскопии')
    def test_dermoscopy_calm(self):
        self.check_example('nev-dermoscopy.jpg', 'dermoscopy', 'Когда стоит показать родинку врачу')


if __name__ == '__main__':
    unittest.main()
