"""ДермаСкрин: приём снимков и автоматический анализ дерматоскопии и обычных фото."""

import base64
import hashlib
import io
import json
import math
import os
from pathlib import Path
from threading import Lock

import numpy as np
import tensorflow as tf
from flask import Flask, render_template, request
from PIL import Image, ImageOps, UnidentifiedImageError
from tensorflow import keras


BASE_DIR = Path(__file__).resolve().parent

# Дерматоскопический анализатор: бинарный сигнал «высокий риск» (mel + bcc + akiec).
# Обучен на HAM10000 (grouped v2), порог выбран на валидации и зафиксирован.
ANALYZER_DIR = BASE_DIR / 'model/experiments/mel_reduce_misses/20261127T045257Z'
ANALYZER_PATH = ANALYZER_DIR / 'skin_model_experiment.keras'
ANALYZER_SHA256 = 'ba616bdf4b19ca4c90c91b2420abf54909f485e3f8ba637d4d4adc8b82eeafdb'

# Анализатор обычных фото: 6 классов (MEL, BCC, SCC, ACK, NEV, SEK), PAD-UFES-20, фолд 0.
PHONE_PATH = (BASE_DIR / 'model/experiments/phone_carcinoma_v1/weights/'
              'multiclass_fold_0_fine_epoch-5.keras')
PHONE_SHA256 = '76f035acad325225a8fc9b6f09272dc038f69f22384d8636ddd19154ab324ca5'
PHONE_THRESHOLDS = {
    # Рабочая точка выбрана на внутренней валидации фолда с долей ложных
    # сигналов около 10% (в пользу чувствительности).
    'melanoma': 0.5725840330123901,
    'other_cancer': 0.7002955973148346,
}

IMG_SIZE = (224, 224)
MAX_PHOTO_BYTES = 15 * 1024 * 1024
MAX_PIXELS = 24_000_000
FORMATS = {'JPEG', 'PNG', 'WEBP'}
STYLES = {'light', 'ink'}
CAPTURE_TYPES = {'photo': 'Обычное фото', 'dermoscopy': 'Дерматоскопия'}
HEIC_SUFFIXES = ('.heic', '.heif')

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = MAX_PHOTO_BYTES + 64 * 1024
_bundles = {}
_bundle_lock = Lock()


def selected_style():
    style = request.args.get('style', request.form.get('style', 'light'))
    return style if style in STYLES else 'light'


def show_upload(error=None, status=200, capture='photo'):
    return render_template('index.html', style=selected_style(), error=error,
                           capture=capture, capture_types=CAPTURE_TYPES), status


def file_sha256(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def get_analyzer(kind):
    """Ленивая загрузка анализатора с проверкой контрольной суммы.

    kind: 'dermoscopy' — анализатор дерматоскопии, 'photo' — анализатор обычных фото.
    Возвращает (analyzer, config), где config — порог или словарь порогов.
    """
    with _bundle_lock:
        if kind in _bundles:
            return _bundles[kind]

        if kind == 'dermoscopy':
            if file_sha256(ANALYZER_PATH) != ANALYZER_SHA256:
                raise ValueError('Checksum does not match the locked experiment')
            manifest = json.loads((ANALYZER_DIR / 'locked_operating_points.json').read_text(encoding='utf-8'))
            threshold = float(manifest['val']['experiment']['threshold'])
            if not 0 <= threshold <= 1:
                raise ValueError('Invalid threshold')
            config = {'threshold': threshold}
            path = ANALYZER_PATH
        elif kind == 'photo':
            if file_sha256(PHONE_PATH) != PHONE_SHA256:
                raise ValueError('Checksum does not match the locked experiment')
            config = dict(PHONE_THRESHOLDS)
            path = PHONE_PATH
        else:
            raise ValueError(f'Unknown analyzer kind: {kind}')

        analyzer = keras.models.load_model(path, compile=False)
        _bundles[kind] = (analyzer, config)
        return _bundles[kind]


def open_photo(upload):
    filename = (upload.filename or '').lower()
    if filename.endswith(HEIC_SUFFIXES):
        raise ValueError('Формат HEIC (так снимает iPhone по умолчанию) не поддерживается. '
                         'Сохраните снимок как JPEG или загрузите PNG или WebP.')
    data = upload.stream.read(MAX_PHOTO_BYTES + 1)
    if len(data) > MAX_PHOTO_BYTES:
        raise ValueError('Файл больше 15 МБ. Выберите снимок меньшего размера.')
    try:
        with Image.open(io.BytesIO(data), formats=sorted(FORMATS)) as image:
            if getattr(image, 'is_animated', False):
                raise ValueError('Загрузите один снимок без анимации.')
            if image.width * image.height > MAX_PIXELS:
                raise ValueError('Снимок больше 24 мегапикселей. Уменьшите его разрешение.')
            if min(image.size) < 224:
                raise ValueError('Нужен снимок не меньше 224 × 224 пикселей.')
            oriented = ImageOps.exif_transpose(image)
            if 'A' in oriented.getbands() or 'transparency' in oriented.info:
                rgba = oriented.convert('RGBA')
                rgb = Image.new('RGB', rgba.size, 'white')
                rgb.paste(rgba, mask=rgba.getchannel('A'))
            else:
                rgb = oriented.convert('RGB')
            jpeg = data if image.format == 'JPEG' and image.mode == 'RGB' and image.getexif().get(274, 1) == 1 else None
            return rgb, jpeg
    except (UnidentifiedImageError, OSError, SyntaxError, Image.DecompressionBombError) as exc:
        raise ValueError('Снимок не открылся. Выберите исправный файл JPEG, PNG или WebP.') from exc


def preview_url(photo):
    preview = photo.copy()
    preview.thumbnail((960, 960))
    with io.BytesIO() as data:
        preview.save(data, format='JPEG', quality=86)
        return 'data:image/jpeg;base64,' + base64.b64encode(data.getvalue()).decode('ascii')


def score_photo(kind, photo, jpeg):
    analyzer, config = get_analyzer(kind)
    rgb = tf.image.decode_jpeg(jpeg, channels=3) if jpeg else np.asarray(photo)
    frame = tf.image.resize(rgb, IMG_SIZE, method='bilinear')
    output = analyzer(tf.expand_dims(frame, axis=0), training=False)[0].numpy()

    if kind == 'dermoscopy':
        score = float(output[0])
        if not math.isfinite(score) or not 0 <= score <= 1:
            raise ValueError('Invalid score')
        return {'kind': kind, 'score': score, 'threshold': config['threshold']}

    probabilities = [float(value) for value in output]
    if len(probabilities) != 6 or not all(math.isfinite(p) and 0 <= p <= 1 for p in probabilities):
        raise ValueError('Invalid scores')
    return {
        'kind': kind,
        'melanoma': probabilities[0],
        'other_cancer': probabilities[1] + probabilities[2],
        'thresholds': config,
    }


def percent(value):
    share = value * 100
    text = f'{share:.1f}' if share < 10 else f'{share:.0f}'
    return text.replace('.', ',') + '%'


DANGER_LEAD = ('Запишитесь на очный осмотр и покажите врачу этот снимок. '
               'Автоматический анализ может ошибаться.')
CALM_LEAD = ('Если родинка появилась недавно, отличается от других, меняет размер, '
             'форму или цвет, зудит или кровоточит, запишитесь к дерматологу. '
             'По результату анализа исключить рак кожи нельзя.')

DERMOSCOPY_FACT = 'Этот режим проверяли на снимках через дерматоскоп.'
PHONE_FACT = ('Анализ проверяли на клинических снимках со смартфона. '
              'Точность на домашних снимках ещё не проверена.')


def build_verdict(kind, result):
    if kind == 'dermoscopy':
        score = result['score']
        threshold = result['threshold']
        danger = score >= threshold
        title = 'Покажите родинку дерматологу' if danger else 'Когда стоит показать родинку врачу'
        metrics = [('Балл анализа', percent(score)),
                   ('Порог предупреждения', percent(threshold))]
        fact = DERMOSCOPY_FACT
    else:
        melanoma = result['melanoma']
        other_cancer = result['other_cancer']
        thresholds = result['thresholds']
        danger = (melanoma >= thresholds['melanoma']
                  or other_cancer >= thresholds['other_cancer'])
        title = 'Покажите этот участок кожи дерматологу' if danger else 'Когда стоит показать родинку врачу'
        metrics = [
            ('Балл анализа: меланома', percent(melanoma)),
            ('Порог предупреждения: меланома', percent(thresholds['melanoma'])),
            ('Балл анализа: другие раки кожи', percent(other_cancer)),
            ('Порог предупреждения: другие раки кожи', percent(thresholds['other_cancer'])),
        ]
        fact = PHONE_FACT

    return {
        'danger': danger,
        'title': title,
        'lead': DANGER_LEAD if danger else CALM_LEAD,
        'metrics': metrics,
        'fact': fact,
    }


@app.after_request
def prevent_result_caching(response):
    if request.endpoint == 'predict':
        response.headers['Cache-Control'] = 'no-store'
    return response


@app.get('/')
def index():
    return show_upload()


@app.errorhandler(413)
def photo_too_large(error):
    return render_template('index.html', style='light', capture='photo', capture_types=CAPTURE_TYPES,
                           error='Файл больше 15 МБ. Выберите снимок меньшего размера.'), 413


@app.post('/predict')
def predict():
    capture = request.form.get('capture', 'photo')
    if capture not in CAPTURE_TYPES:
        return show_upload('Укажите тип снимка.', 400)
    upload = request.files.get('photo')
    if not upload or not upload.filename:
        return show_upload('Сначала добавьте снимок.', 400, capture)

    try:
        photo, jpeg = open_photo(upload)
    except ValueError as exc:
        return show_upload(str(exc), 400, capture)

    try:
        result = score_photo(capture, photo, jpeg)
    except (OSError, ValueError, RuntimeError, tf.errors.OpError):
        app.logger.exception('Analysis failed')
        return show_upload('Анализ сейчас недоступен. Попробуйте ещё раз позже.', 503, capture)

    verdict = build_verdict(capture, result)
    return render_template('result.html', style=selected_style(), capture=CAPTURE_TYPES[capture],
                           photo=preview_url(photo), dimensions=photo.size, verdict=verdict)


if __name__ == '__main__':
    app.run(host='127.0.0.1', port=int(os.environ.get('PORT', 5000)), debug=False)
