"""ДермаСкрин: приём снимков и локальный анализ дерматоскопии и обычных фото."""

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

# Дерматоскопическая модель (MEL 4): бинарный классификатор «высокий риск».
# Обучена на HAM10000 (grouped v2), порог выбран на валидации и зафиксирован.
MODEL_DIR = BASE_DIR / 'model/experiments/mel_reduce_misses/20261127T045257Z'
MODEL_PATH = MODEL_DIR / 'skin_model_experiment.keras'
MODEL_SHA256 = 'ba616bdf4b19ca4c90c91b2420abf54909f485e3f8ba637d4d4adc8b82eeafdb'

# Модель для обычных фото: 6 классов (MEL, BCC, SCC, ACK, NEV, SEK), PAD-UFES-20, фолд 0.
PHONE_MODEL_PATH = (BASE_DIR / 'model/experiments/phone_carcinoma_v1/weights/'
                    'multiclass_fold_0_fine_epoch-5.keras')
PHONE_MODEL_SHA256 = '76f035acad325225a8fc9b6f09272dc038f69f22384d8636ddd19154ab324ca5'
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


def get_model(kind):
    """Ленивая загрузка модели с проверкой контрольной суммы.

    kind: 'dermoscopy' — MEL 4, 'photo' — модель для обычных фото.
    Возвращает (model, config), где config — порог или словарь порогов.
    """
    with _bundle_lock:
        if kind in _bundles:
            return _bundles[kind]

        if kind == 'dermoscopy':
            if file_sha256(MODEL_PATH) != MODEL_SHA256:
                raise ValueError('Model checksum does not match the locked experiment')
            manifest = json.loads((MODEL_DIR / 'locked_operating_points.json').read_text(encoding='utf-8'))
            threshold = float(manifest['val']['experiment']['threshold'])
            if not 0 <= threshold <= 1:
                raise ValueError('Invalid model threshold')
            config = {'threshold': threshold}
            path = MODEL_PATH
        elif kind == 'photo':
            if file_sha256(PHONE_MODEL_PATH) != PHONE_MODEL_SHA256:
                raise ValueError('Phone model checksum does not match the locked experiment')
            config = dict(PHONE_THRESHOLDS)
            path = PHONE_MODEL_PATH
        else:
            raise ValueError(f'Unknown model kind: {kind}')

        model = keras.models.load_model(path, compile=False)
        _bundles[kind] = (model, config)
        return _bundles[kind]


def open_photo(upload):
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
        raise ValueError('Снимок не открылся. Выберите исправный файл JPG, PNG или WebP.') from exc


def preview_url(photo):
    preview = photo.copy()
    preview.thumbnail((960, 960))
    with io.BytesIO() as data:
        preview.save(data, format='JPEG', quality=86)
        return 'data:image/jpeg;base64,' + base64.b64encode(data.getvalue()).decode('ascii')


def score_photo(kind, photo, jpeg):
    model, config = get_model(kind)
    rgb = tf.image.decode_jpeg(jpeg, channels=3) if jpeg else np.asarray(photo)
    frame = tf.image.resize(rgb, IMG_SIZE, method='bilinear')
    output = model(tf.expand_dims(frame, axis=0), training=False)[0].numpy()

    if kind == 'dermoscopy':
        score = float(output[0])
        if not math.isfinite(score) or not 0 <= score <= 1:
            raise ValueError('Invalid model score')
        return {'kind': kind, 'score': score, 'threshold': config['threshold']}

    probabilities = [float(value) for value in output]
    if len(probabilities) != 6 or not all(math.isfinite(p) and 0 <= p <= 1 for p in probabilities):
        raise ValueError('Invalid model scores')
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


DANGER_STEPS = [
    'Запишитесь к дерматологу — лучше в ближайшие дни.',
    'Покажите врачу этот снимок и расскажите, что именно насторожило.',
    'Не пытайтесь удалять или лечить образование самостоятельно.',
]
CALM_STEPS = [
    'Понаблюдайте за родинкой и сравните с новым фото через 1–3 месяца.',
    'Если родинка растёт, меняет цвет, зудит или кровоточит — идите к врачу.',
    'Плановый осмотр у дерматолога не помешает, если остаются сомнения.',
]

DERMOSCOPY_MODEL_LINE = ('Модель: skin_model_experiment.keras (MobileNetV2, HAM10000). '
                         'На отложенном тесте находит 134 из 223 меланом; '
                         '157 из 1 610 доброкачественных снимков отмечены ошибочно.')
PHONE_MODEL_LINE = ('Модель: multiclass_fold_0_fine_epoch-5.keras (MobileNetV2, PAD-UFES-20). '
                    'Обучена на клинических фото с телефона; на домашних снимках '
                    'ошибается чаще. Пороги зафиксированы на валидации.')


def build_verdict(kind, result):
    if kind == 'dermoscopy':
        score = result['score']
        threshold = result['threshold']
        danger = score >= threshold
        if danger:
            title = 'Есть сходство с опасными образованиями'
            lead = ('Модель увидела признаки, похожие на меланому, базалиому или '
                    'актинический кератоз. Это не диагноз, но повод показаться дерматологу.')
        else:
            title = 'Выраженного сходства не найдено'
            lead = ('Модель не увидела выраженного сходства с опасными образованиями. '
                    'Но часть меланом она пропускает, поэтому при изменениях родинки '
                    'всё равно обратитесь к врачу.')
        scores = [{'label': 'Сходство с опасными образованиями',
                   'value': percent(score),
                   'width': round(max(2.0, min(100.0, score * 100)), 1)}]
        metrics = [('Сходство с опасными образованиями', percent(score)),
                   ('Порог тревоги', percent(threshold))]
        note = ('Модель оценивает сходство с опасными образованиями по дерматоскопическому снимку. '
                'Оценка — не вероятность болезни.')
        model_line = DERMOSCOPY_MODEL_LINE
    else:
        melanoma = result['melanoma']
        other_cancer = result['other_cancer']
        thresholds = result['thresholds']
        flagged_melanoma = melanoma >= thresholds['melanoma']
        flagged_cancer = other_cancer >= thresholds['other_cancer']
        danger = flagged_melanoma or flagged_cancer
        if flagged_melanoma:
            title = 'Есть признаки, похожие на меланому'
            lead = ('Модель считает, что снимок похож на меланому. Это не диагноз, '
                    'но веская причина показаться дерматологу в ближайшие дни.')
        elif flagged_cancer:
            title = 'Есть признаки, похожие на другой рак кожи'
            lead = ('Модель заметила сходство с базалиомой или плоскоклеточным раком. '
                    'Покажитесь дерматологу, чтобы проверить образование.')
        else:
            title = 'Явных признаков рака кожи не найдено'
            lead = ('Модель не увидела сходства с опасными образованиями. Это не гарантия: '
                    'часть меланом модель пропускает, поэтому следите за родинкой.')
        scores = [
            {'label': 'Сходство с меланомой',
             'value': percent(melanoma),
             'width': round(max(2.0, min(100.0, melanoma * 100)), 1)},
            {'label': 'Сходство с другими раками кожи',
             'value': percent(other_cancer),
             'width': round(max(2.0, min(100.0, other_cancer * 100)), 1)},
        ]
        metrics = [('Сходство с меланомой', percent(melanoma)),
                   ('Порог тревоги для меланомы', percent(thresholds['melanoma'])),
                   ('Сходство с другими раками кожи', percent(other_cancer)),
                   ('Порог тревоги для них', percent(thresholds['other_cancer']))]
        note = ('Оценки модели по снимку с телефона. Это не вероятность болезни: '
                'на домашних фото модель ошибается чаще, чем на клинических.')
        model_line = PHONE_MODEL_LINE

    return {
        'danger': danger,
        'badge': 'Модель отметила снимок' if danger else 'Модель не отметила снимок',
        'title': title,
        'lead': lead,
        'scores': scores,
        'note': note,
        'steps': DANGER_STEPS if danger else CALM_STEPS,
        'metrics': metrics,
        'model_line': model_line,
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
        app.logger.exception('Model inference failed')
        return show_upload('Анализ сейчас недоступен. Попробуйте ещё раз позже.', 503, capture)

    verdict = build_verdict(capture, result)
    return render_template('result.html', style=selected_style(), capture=CAPTURE_TYPES[capture],
                           photo=preview_url(photo), dimensions=photo.size, verdict=verdict)


if __name__ == '__main__':
    app.run(host='127.0.0.1', port=int(os.environ.get('PORT', 5000)), debug=False)
