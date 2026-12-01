/* Оформление, предпросмотр снимка и примеры для Flask-версии. */
const themes = document.querySelectorAll('[data-theme]');
const themeField = document.querySelector('input[name="style"]');
const MAX_BYTES = 15 * 1024 * 1024;

for (const link of themes) {
  link.addEventListener('click', (event) => {
    if (event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
    event.preventDefault();
    const style = link.dataset.theme;
    document.documentElement.dataset.style = style;
    for (const option of themes) {
      if (option === link) option.setAttribute('aria-current', 'true');
      else option.removeAttribute('aria-current');
    }
    if (themeField) themeField.value = style;
    for (const home of document.querySelectorAll('[data-home]')) {
      const url = new URL(home.href);
      url.searchParams.set('style', style);
      home.href = url;
    }
    const current = new URL(window.location.href);
    current.searchParams.set('style', style);
    history.replaceState(null, '', current);
  });
}

const input = document.querySelector('#photo');
if (input) {
  const picker = input.closest('.file-picker');
  const preview = picker.querySelector('.selected-photo');
  const prompt = picker.querySelector('.file-picker-prompt');
  const replace = picker.querySelector('.replace-photo');
  const fileName = document.querySelector('#file-name');
  const error = document.querySelector('#file-error');
  const form = input.form;
  const submit = form.querySelector('[data-submit]');
  let objectUrl;
  let submitting = false;

  function showError(message) {
    error.hidden = !message;
    error.textContent = message || '';
  }

  function isHeic(file) {
    return /\.(heic|heif)$/i.test(file.name || '') || /heic|heif/i.test(file.type || '');
  }

  function validate(file) {
    if (!file) return 'Сначала выберите снимок.';
    if (isHeic(file)) {
      return 'Формат HEIC (так снимает iPhone по умолчанию) не поддерживается. Сохраните снимок как JPEG или загрузите PNG или WebP.';
    }
    const typeOk = ['image/jpeg', 'image/png', 'image/webp'].includes(file.type)
      || /\.(jpe?g|png|webp)$/i.test(file.name || '');
    if (!typeOk) return 'Поддерживаются JPEG, PNG и WebP. Выберите файл в одном из этих форматов.';
    if (file.size > MAX_BYTES) return 'Файл больше 15 МБ. Выберите снимок меньшего размера.';
    if (file.size < 1024) return 'Файл слишком маленький — похоже, он повреждён. Выберите другой снимок.';
    return '';
  }

  function showFile() {
    if (objectUrl) URL.revokeObjectURL(objectUrl);
    objectUrl = undefined;
    preview.removeAttribute('src');
    const file = input.files[0];
    const problem = validate(file);
    showError(problem);
    const visible = Boolean(file) && !problem;
    submit.disabled = !visible;
    fileName.textContent = visible ? `${file.name} · ${(file.size / (1024 * 1024)).toFixed(1)} МБ` : '';
    prompt.hidden = visible;
    preview.hidden = replace.hidden = !visible;
    if (visible) {
      objectUrl = URL.createObjectURL(file);
      preview.src = objectUrl;
    }
  }

  function setFile(file, label) {
    const transfer = new DataTransfer();
    transfer.items.add(file);
    input.files = transfer.files;
    showFile();
    if (label) fileName.textContent = label;
  }

  preview.addEventListener('error', () => {
    preview.hidden = replace.hidden = true;
    prompt.hidden = false;
  });
  input.addEventListener('change', showFile);
  picker.addEventListener('dragover', (event) => {
    event.preventDefault();
    picker.classList.add('is-over');
  });
  picker.addEventListener('dragleave', () => picker.classList.remove('is-over'));
  picker.addEventListener('drop', (event) => {
    event.preventDefault();
    picker.classList.remove('is-over');
    if (!event.dataTransfer.files.length) return;
    setFile(event.dataTransfer.files[0]);
  });

  for (const button of document.querySelectorAll('[data-example]')) {
    button.addEventListener('click', async () => {
      try {
        button.disabled = true;
        const response = await fetch(button.dataset.example);
        if (!response.ok) throw new Error('example failed');
        const blob = await response.blob();
        const name = (button.dataset.example.split('/').pop() || 'example.jpg');
        const file = new File([blob], name, { type: blob.type || 'image/jpeg' });
        const radio = form.querySelector(`input[name="capture"][value="${button.dataset.type}"]`);
        if (radio) radio.checked = true;
        setFile(file, 'Пример снимка');
        if (!submit.disabled) form.requestSubmit();
      } catch (err) {
        showError('Не удалось загрузить пример. Выберите свой снимок.');
      } finally {
        button.disabled = false;
      }
    });
  }

  window.addEventListener('pageshow', () => {
    submitting = false;
    showFile();
    submit.textContent = 'Проверить снимок';
  });

  form.addEventListener('submit', (event) => {
    if (submitting) {
      event.preventDefault();
      return;
    }
    submitting = true;
    submit.textContent = 'Обрабатываю снимок…';
    submit.disabled = true;
  });
}
