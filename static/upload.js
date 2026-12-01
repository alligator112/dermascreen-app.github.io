const themes = document.querySelectorAll('[data-theme]');
const themeField = document.querySelector('input[name="style"]');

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

  function showFile() {
    if (objectUrl) URL.revokeObjectURL(objectUrl);
    objectUrl = undefined;
    preview.removeAttribute('src');
    const file = input.files[0];
    const tooLarge = file && file.size > 12 * 1024 * 1024;
    const visible = Boolean(file && !tooLarge);
    error.hidden = !tooLarge;
    error.textContent = tooLarge ? 'Файл больше 12 МБ. Выберите снимок меньшего размера.' : '';
    submit.disabled = Boolean(tooLarge);
    fileName.textContent = visible ? file.name : '';
    prompt.hidden = visible;
    preview.hidden = replace.hidden = !visible;
    if (visible) {
      objectUrl = URL.createObjectURL(file);
      preview.src = objectUrl;
    }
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
    const transfer = new DataTransfer();
    transfer.items.add(event.dataTransfer.files[0]);
    input.files = transfer.files;
    showFile();
  });
  window.addEventListener('pageshow', () => {
    showFile();
    submit.textContent = 'Продолжить';
  });
  form.addEventListener('submit', () => {
    submit.textContent = 'Обрабатываем снимок…';
    submit.disabled = true;
  });
}
