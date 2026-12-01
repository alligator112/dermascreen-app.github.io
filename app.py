"""ДермаСкрин: приём снимков и локальный анализ дерматоскопии."""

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


MODEL_DIR = Path(__file__).resolve().parent / 'model/experiments/mel_reduce_misses/20261127T045257Z'
MODEL_PATH = MODEL_DIR / 'skin_model_experiment.keras'
MODEL_SHA256 = 'ba616bdf4b19ca4c90c91b2420abf54909f485e3f8ba637d4d4adc8b82eeafdb'
IMG_SIZE = (224, 224)
MAX_PHOTO_BYTES = 12 * 1024 * 1024
MAX_PIXELS = 24_000_000
FORMATS = {'JPEG', 'PNG', 'WEBP'}
STYLES = {'light', 'ink'}
CAPTURE_TYPES = {'photo': 'Обычное фото', 'dermoscopy': 'Дерматоскопия'}

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = MAX_PHOTO_BYTES + 64 * 1024
_model_bundle = None
_model_lock = Lock()


def selected_style():
    style = request.args.get('style', request.form.get('style', 'light'))
    return style if style in STYLES else 'light'


def show_upload(error=None, status=200, capture='photo'):
    return render_template('index.html', style=selected_style(), error=error,
                           capture=capture, capture_types=CAPTURE_TYPES), status


def get_model():
    global _model_bundle
    with _model_lock:
        if _model_bundle is None:
            with MODEL_PATH.open('rb') as stream:
                if hashlib.file_digest(stream, 'sha256').hexdigest() != MODEL_SHA256:
                    raise ValueError('Model checksum does not match the locked experiment')
            manifest = json.loads((MODEL_DIR / 'locked_operating_points.json').read_text(encoding='utf-8'))
            threshold = float(manifest['val']['experiment']['threshold'])
            if not 0 <= threshold <= 1:
                raise ValueError('Invalid model threshold')
            _model_bundle = keras.models.load_model(MODEL_PATH, compile=False), threshold
        return _model_bundle


def open_photo(upload):
    data = upload.stream.read(MAX_PHOTO_BYTES + 1)
    if len(data) > MAX_PHOTO_BYTES:
        raise ValueError('Файл больше 12 МБ. Выберите снимок меньшего размера.')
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


def score_photo(photo, jpeg):
    model, threshold = get_model()
    rgb = tf.image.decode_jpeg(jpeg, channels=3) if jpeg else np.asarray(photo)
    frame = tf.image.resize(rgb, IMG_SIZE, method='bilinear')
    score = float(model(tf.expand_dims(frame, axis=0), training=False)[0, 0])
    if not math.isfinite(score) or not 0 <= score <= 1:
        raise ValueError('Invalid model score')
    return score, threshold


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
                           error='Файл больше 12 МБ. Выберите снимок меньшего размера.'), 413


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
    score = threshold = None
    if capture == 'dermoscopy':
        try:
            score, threshold = score_photo(photo, jpeg)
        except (OSError, ValueError, RuntimeError, tf.errors.OpError):
            app.logger.exception('Model inference failed')
            return show_upload('Анализ сейчас недоступен. Попробуйте ещё раз позже.', 503, capture)

    return render_template('result.html', style=selected_style(), capture=CAPTURE_TYPES[capture],
                           photo=preview_url(photo), dimensions=photo.size, score=score, threshold=threshold)


if __name__ == '__main__':
    app.run(host='127.0.0.1', port=int(os.environ.get('PORT', 5000)), debug=False)
