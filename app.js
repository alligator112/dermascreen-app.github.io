/* ДермаСкрин — браузерный анализ снимка.
   Модели загружаются с этого же сайта и работают локально (TensorFlow.js).
   Снимок не покидает устройство. */
(() => {
  'use strict';

  const CFG = window.DERMASCREEN;
  const $ = (id) => document.getElementById(id);
  const THEME_KEY = 'dermascreen-theme';
  const INPUT_SIZE = 224;

  const state = {
    file: null,
    objectUrl: null,
    type: 'photo',
    models: { photo: null, dermoscopy: null },
    loading: { photo: null, dermoscopy: null },
    busy: false
  };

  const el = {
    form: $('upload-form'),
    picker: $('file-picker'),
    input: $('photo'),
    prompt: $('picker-prompt'),
    preview: $('selected-photo'),
    replace: $('replace-photo'),
    fileName: $('file-name'),
    fileError: $('file-error'),
    submit: $('submit-button'),
    status: $('model-status'),
    result: $('result'),
    badge: $('result-badge'),
    title: $('result-title'),
    lead: $('result-lead'),
    scoreBlock: $('score-block'),
    scoreRowMain: $('score-row-main'),
    scoreMainLabel: $('score-main-label'),
    scoreMainValue: $('score-main-value'),
    scoreMainBar: $('score-main-bar'),
    scoreRowSecond: $('score-row-second'),
    scoreSecondValue: $('score-second-value'),
    scoreSecondBar: $('score-second-bar'),
    scoreNote: $('score-note'),
    verdict: $('verdict'),
    nextSteps: $('next-steps'),
    detailsMetrics: $('details-metrics'),
    detailsModel: $('details-model'),
    resultPhoto: $('result-photo'),
    resultCapture: $('result-capture'),
    resultDimensions: $('result-dimensions'),
    again: $('again-button'),
    back: $('result-back')
  };

  /* ---------- Тема оформления ---------- */
  function applyTheme(theme) {
    document.documentElement.setAttribute('data-style', theme === 'ink' ? 'ink' : 'light');
    document.querySelectorAll('[data-theme]').forEach((button) => {
      button.setAttribute('aria-pressed', String(button.dataset.theme === theme));
    });
    try { localStorage.setItem(THEME_KEY, theme); } catch (e) { /* приватный режим */ }
  }

  function initTheme() {
    let theme = null;
    try { theme = localStorage.getItem(THEME_KEY); } catch (e) { /* ignore */ }
    if (!theme) {
      theme = window.matchMedia && window.matchMedia('(prefers-color-scheme: dark)').matches ? 'ink' : 'light';
    }
    applyTheme(theme);
    document.querySelectorAll('[data-theme]').forEach((button) => {
      button.addEventListener('click', () => applyTheme(button.dataset.theme));
    });
  }

  /* ---------- Сообщения ---------- */
  function setStatus(text, kind) {
    el.status.textContent = text;
    el.status.classList.toggle('is-ready', kind === 'ready');
    el.status.classList.toggle('is-busy', kind === 'busy');
  }

  function showError(text) {
    el.fileError.textContent = text;
    el.fileError.hidden = !text;
  }

  function clearError() { showError(''); }

  /* ---------- Файл ---------- */
  function humanSize(bytes) {
    return bytes >= 1024 * 1024 ? `${(bytes / (1024 * 1024)).toFixed(1)} МБ` : `${Math.round(bytes / 1024)} КБ`;
  }

  function validateFile(file) {
    if (!file) return 'Сначала выберите снимок.';
    const typeOk = CFG.formats.includes(file.type) || /\.(jpe?g|png|webp)$/i.test(file.name || '');
    if (!typeOk) return 'Поддерживаются JPG, PNG и WebP. Выберите другой файл.';
    if (file.size > CFG.maxFileBytes) {
      return `Файл весит ${humanSize(file.size)} — это больше 15 МБ. Уменьшите снимок и попробуйте снова.`;
    }
    if (file.size < 1024) return 'Файл слишком маленький — похоже, он повреждён.';
    return '';
  }

  function setFile(file, sourceLabel) {
    const problem = validateFile(file);
    if (problem) { showError(problem); return false; }
    clearError();

    if (state.objectUrl) URL.revokeObjectURL(state.objectUrl);
    state.file = file;
    state.objectUrl = URL.createObjectURL(file);

    el.preview.src = state.objectUrl;
    el.preview.hidden = false;
    el.prompt.hidden = true;
    el.replace.hidden = false;
    el.fileName.textContent = sourceLabel || `${file.name} · ${humanSize(file.size)}`;
    el.submit.disabled = false;
    return true;
  }

  function clearResult() {
    el.result.hidden = true;
    el.verdict.hidden = true;
    el.result.classList.remove('is-danger', 'is-calm');
  }

  /* ---------- Загрузка модели ---------- */
  function loadModel(type) {
    if (state.models[type]) return Promise.resolve(state.models[type]);
    if (state.loading[type]) return state.loading[type];

    const modelCfg = CFG.models[type];
    const label = type === 'dermoscopy' ? 'дерматоскопии' : 'обычных фото';
    setStatus(`Загружаю модель для ${label}… Один раз, около 10 МБ.`, 'busy');

    state.loading[type] = (async () => {
      if (typeof window.tf === 'undefined') {
        throw new Error('TFJS_UNAVAILABLE');
      }
      await window.tf.ready();
      const model = await window.tf.loadLayersModel(`${modelCfg.url}?v=${CFG.version}`);
      state.models[type] = model;
      setStatus('Модель загружена. Можно проверять снимок.', 'ready');
      return model;
    })();

    state.loading[type].catch(() => {
      state.loading[type] = null;
      setStatus('Не удалось загрузить модель. Проверьте интернет и попробуйте ещё раз.');
    });

    return state.loading[type];
  }

  /* ---------- Предобработка ---------- */
  async function decodeImage(file) {
    if (window.createImageBitmap) {
      try {
        const bitmap = await createImageBitmap(file, { imageOrientation: 'from-image' });
        return bitmap;
      } catch (e) { /* fallback ниже */ }
    }
    return await new Promise((resolve, reject) => {
      const image = new Image();
      image.onload = () => resolve(image);
      image.onerror = () => reject(new Error('DECODE_FAILED'));
      image.src = URL.createObjectURL(file);
    });
  }

  function toTensor(image) {
    // Масштабируем так же, как при обучении: bilinear-resize к 224×224
    // с полупиксельными центрами (как tf.image.resize). Своя реализация нужна,
    // потому что tf.image.resizeBilinear в TF.js использует другую сетку отсчёта.
    // Очень большие снимки предварительно уменьшаем на canvas, чтобы не держать
    // в памяти десятки мегапикселей; для снимков до ~2,5 Мп шаг пропускается.
    const maxPixels = 2_500_000;
    const width = image.width || image.naturalWidth || INPUT_SIZE;
    const height = image.height || image.naturalHeight || INPUT_SIZE;
    const scale = Math.min(1, Math.sqrt(maxPixels / (width * height)));
    const sourceWidth = Math.max(1, Math.round(width * scale));
    const sourceHeight = Math.max(1, Math.round(height * scale));

    const canvas = document.createElement('canvas');
    canvas.width = sourceWidth;
    canvas.height = sourceHeight;
    const context = canvas.getContext('2d', { willReadFrequently: true });
    context.imageSmoothingEnabled = scale < 1;
    context.imageSmoothingQuality = 'high';
    context.drawImage(image, 0, 0, sourceWidth, sourceHeight);
    const source = context.getImageData(0, 0, sourceWidth, sourceHeight).data;

    const output = new Float32Array(INPUT_SIZE * INPUT_SIZE * 3);
    const stepX = sourceWidth / INPUT_SIZE;
    const stepY = sourceHeight / INPUT_SIZE;
    const lastX = sourceWidth - 1;
    const lastY = sourceHeight - 1;

    for (let y = 0; y < INPUT_SIZE; y++) {
      const sourceY = Math.min(lastY, Math.max(0, (y + 0.5) * stepY - 0.5));
      const y0 = Math.floor(sourceY);
      const y1 = Math.min(lastY, y0 + 1);
      const fy = sourceY - y0;
      const row0 = y0 * sourceWidth;
      const row1 = y1 * sourceWidth;
      for (let x = 0; x < INPUT_SIZE; x++) {
        const sourceX = Math.min(lastX, Math.max(0, (x + 0.5) * stepX - 0.5));
        const x0 = Math.floor(sourceX);
        const x1 = Math.min(lastX, x0 + 1);
        const fx = sourceX - x0;
        const i00 = (row0 + x0) * 4;
        const i01 = (row0 + x1) * 4;
        const i10 = (row1 + x0) * 4;
        const i11 = (row1 + x1) * 4;
        const target = (y * INPUT_SIZE + x) * 3;
        for (let c = 0; c < 3; c++) {
          const top = source[i00 + c] * (1 - fx) + source[i01 + c] * fx;
          const bottom = source[i10 + c] * (1 - fx) + source[i11 + c] * fx;
          output[target + c] = top * (1 - fy) + bottom * fy;
        }
      }
    }

    return window.tf.tensor4d(output, [1, INPUT_SIZE, INPUT_SIZE, 3]).div(127.5).sub(1);
  }

  /* ---------- Анализ ---------- */
  function percent(value) {
    const p = value * 100;
    return `${p < 10 ? p.toFixed(1) : Math.round(p)}%`;
  }

  function setBar(bar, value) {
    bar.style.width = `${Math.max(2, Math.min(100, value * 100))}%`;
  }

  const TEXTS = {
    danger: {
      badge: 'Модель отметила снимок',
      steps: [
        'Запишитесь к дерматологу — лучше в ближайшие дни.',
        'Покажите врачу этот снимок и расскажите, что именно насторожило.',
        'Не пытайтесь удалять или лечить образование самостоятельно.'
      ]
    },
    calm: {
      badge: 'Модель не отметила снимок',
      steps: [
        'Понаблюдайте за родинкой и сравните с новым фото через 1–3 месяца.',
        'Если родинка растёт, меняет цвет, зудит или кровоточит — идите к врачу.',
        'Плановый осмотр у дерматолога не помешает, если остаются сомнения.'
      ]
    }
  };

  function renderResult(type, values, image) {
    const modelCfg = CFG.models[type];
    let danger = false;
    let title = '';
    let lead = '';
    let metrics = [];

    if (type === 'dermoscopy') {
      const score = values[0];
      const flagged = score >= modelCfg.threshold;
      danger = flagged;
      el.scoreMainLabel.textContent = 'Сходство с опасными образованиями';
      el.scoreMainValue.textContent = percent(score);
      setBar(el.scoreMainBar, score);
      el.scoreRowSecond.hidden = true;
      title = flagged ? 'Есть сходство с опасными образованиями' : 'Выраженного сходства не найдено';
      lead = flagged
        ? 'Модель увидела признаки, похожие на меланому, базалиому или актинический кератоз. Это не диагноз, но повод показаться дерматологу.'
        : 'Модель не увидела выраженного сходства с опасными образованиями. Но часть меланом она пропускает, поэтому при изменениях родинки всё равно обратитесь к врачу.';
      el.scoreNote.textContent = 'Модель оценивает сходство с опасными образованиями по дерматоскопическому снимку. Оценка — не вероятность болезни.';
      metrics = [
        ['Сходство с опасными образованиями', percent(score)],
        ['Порог тревоги', percent(modelCfg.threshold)]
      ];
    } else {
      const melanoma = values[0];
      const otherCancer = values[1] + values[2];
      const flaggedMelanoma = melanoma >= modelCfg.thresholds.melanoma;
      const flaggedCancer = otherCancer >= modelCfg.thresholds.otherCancer;
      danger = flaggedMelanoma || flaggedCancer;

      el.scoreMainLabel.textContent = 'Сходство с меланомой';
      el.scoreMainValue.textContent = percent(melanoma);
      setBar(el.scoreMainBar, melanoma);
      el.scoreRowSecond.hidden = false;
      el.scoreSecondValue.textContent = percent(otherCancer);
      setBar(el.scoreSecondBar, otherCancer);

      if (flaggedMelanoma) {
        title = 'Есть признаки, похожие на меланому';
        lead = 'Модель считает, что снимок похож на меланому. Это не диагноз, но веская причина показаться дерматологу в ближайшие дни.';
      } else if (flaggedCancer) {
        title = 'Есть признаки, похожие на другой рак кожи';
        lead = 'Модель заметила сходство с базалиомой или плоскоклеточным раком. Покажитесь дерматологу, чтобы проверить образование.';
      } else {
        title = 'Явных признаков рака кожи не найдено';
        lead = 'Модель не увидела сходства с опасными образованиями. Это не гарантия: часть меланом модель пропускает, поэтому следите за родинкой.';
      }
      el.scoreNote.textContent = 'Оценки модели по снимку с телефона. Это не вероятность болезни: на домашних фото модель ошибается чаще, чем на клинических.';
      metrics = [
        ['Сходство с меланомой', percent(melanoma)],
        ['Порог тревоги для меланомы', percent(modelCfg.thresholds.melanoma)],
        ['Сходство с другими раками кожи', percent(otherCancer)],
        ['Порог тревоги для них', percent(modelCfg.thresholds.otherCancer)]
      ];
    }

    const tone = danger ? TEXTS.danger : TEXTS.calm;
    el.badge.textContent = tone.badge;
    el.title.textContent = title;
    el.lead.textContent = lead;

    el.result.classList.toggle('is-danger', danger);
    el.result.classList.toggle('is-calm', !danger);
    el.nextSteps.replaceChildren(...tone.steps.map((text) => {
      const item = document.createElement('li');
      item.textContent = text;
      return item;
    }));
    el.verdict.hidden = false;

    el.detailsMetrics.replaceChildren(...metrics.map(([term, value]) => {
      const wrap = document.createElement('div');
      const dt = document.createElement('dt');
      dt.textContent = term;
      const dd = document.createElement('dd');
      dd.textContent = value;
      wrap.append(dt, dd);
      return wrap;
    }));
    el.detailsModel.textContent = `Модель: ${modelCfg.checkpoint}. Обучена на ${modelCfg.trainedOn}. ${modelCfg.stats}.`;

    el.resultPhoto.src = state.objectUrl;
    el.resultCapture.textContent = type === 'dermoscopy' ? 'Дерматоскопия' : 'Обычное фото';
    const width = image.width || 0;
    const height = image.height || 0;
    el.resultDimensions.textContent = width && height ? `${width} × ${height} пикс.` : '';

    el.result.hidden = false;
    document.querySelector('.workbench').hidden = true;
    el.result.scrollIntoView({ behavior: 'smooth', block: 'start' });
    el.title.setAttribute('tabindex', '-1');
    el.title.focus({ preventScroll: true });
  }

  async function analyze() {
    if (state.busy) return;
    const problem = validateFile(state.file);
    if (problem) { showError(problem); return; }

    state.busy = true;
    el.submit.disabled = true;
    el.submit.textContent = 'Проверяю…';
    clearError();
    clearResult();

    try {
      const model = await loadModel(state.type);
      setStatus('Анализирую снимок…', 'busy');

      const image = await decodeImage(state.file);
      const tensor = toTensor(image);
      let prediction;
      try {
        prediction = model.predict(tensor);
        const values = await prediction.data();
        renderResult(state.type, Array.from(values), image);
      } finally {
        tensor.dispose();
        if (prediction) prediction.dispose();
      }
      setStatus('Готово. Можно проверить другой снимок.', 'ready');
      el.submit.textContent = 'Проверить снимок';
    } catch (error) {
      console.error(error);
      const message = error && error.message === 'TFJS_UNAVAILABLE'
        ? 'Не удалось загрузить библиотеку анализа. Проверьте интернет и обновите страницу.'
        : 'Не получилось обработать снимок. Попробуйте другой файл или обновите страницу.';
      showError(message);
      setStatus('');
      el.submit.textContent = 'Проверить снимок';
    } finally {
      state.busy = false;
      el.submit.disabled = false;
    }
  }

  function resetView() {
    clearResult();
    clearError();
    document.querySelector('.workbench').hidden = false;
    el.submit.textContent = 'Проверить снимок';
    el.submit.disabled = !state.file;
    document.querySelector('.workbench').scrollIntoView({ behavior: 'smooth', block: 'start' });
  }

  /* ---------- События ---------- */
  function initEvents() {
    el.input.addEventListener('change', () => {
      const file = el.input.files && el.input.files[0];
      if (file && setFile(file)) clearResult();
    });

    ['dragenter', 'dragover'].forEach((name) => {
      el.picker.addEventListener(name, (event) => {
        event.preventDefault();
        el.picker.classList.add('is-over');
      });
    });
    ['dragleave', 'drop'].forEach((name) => {
      el.picker.addEventListener(name, (event) => {
        event.preventDefault();
        el.picker.classList.remove('is-over');
      });
    });
    el.picker.addEventListener('drop', (event) => {
      const file = event.dataTransfer && event.dataTransfer.files && event.dataTransfer.files[0];
      if (file && setFile(file)) clearResult();
    });

    document.querySelectorAll('input[name="capture"]').forEach((radio) => {
      radio.addEventListener('change', () => {
        state.type = radio.value;
        clearResult();
        loadModel(state.type).catch(() => {});
      });
    });

    document.querySelectorAll('[data-example]').forEach((button) => {
      button.addEventListener('click', async () => {
        const url = button.dataset.example;
        const type = button.dataset.type;
        const radio = document.querySelector(`input[name="capture"][value="${type}"]`);
        if (radio) { radio.checked = true; state.type = type; }
        try {
          setStatus('Загружаю пример…', 'busy');
          const response = await fetch(url);
          if (!response.ok) throw new Error('EXAMPLE_FAILED');
          const blob = await response.blob();
          const name = url.split('/').pop() || 'example.jpg';
          const file = new File([blob], name, { type: blob.type || 'image/jpeg' });
          if (setFile(file, 'Пример снимка')) {
            await analyze();
          }
        } catch (error) {
          console.error(error);
          showError('Не удалось загрузить пример. Попробуйте выбрать свой снимок.');
          setStatus('');
        }
      });
    });

    el.form.addEventListener('submit', (event) => {
      event.preventDefault();
      analyze();
    });

    el.again.addEventListener('click', resetView);
    el.back.addEventListener('click', (event) => {
      event.preventDefault();
      resetView();
    });
  }

  function initPreload() {
    const start = () => loadModel('photo').catch(() => {});
    if ('requestIdleCallback' in window) {
      requestIdleCallback(start, { timeout: 2500 });
    } else {
      setTimeout(start, 1200);
    }
  }

  initTheme();
  initEvents();
  initPreload();
})();
