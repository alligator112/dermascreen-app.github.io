const { expect, test } = require('@playwright/test');
const path = require('node:path');

const tensorflow = require.resolve('@tensorflow/tfjs/dist/tf.min.js');
const example = (page, name) => page.locator('[data-example="examples/' + name + '.jpg"]');

test.beforeEach(async ({ page }) => {
  await page.route('https://cdn.jsdelivr.net/npm/@tensorflow/tfjs@4.22.0/dist/tf.min.js', route =>
    route.fulfill({ path: tensorflow, contentType: 'text/javascript' }));
});

test('анализирует четыре встроенных примера и освобождает тензоры', async ({ page }) => {
  await page.goto('/');
  const cases = [
    ['nev-phone', 'Когда стоит показать родинку врачу', 'Обычное фото'],
    ['mel-phone', 'Покажите этот участок кожи дерматологу', 'Обычное фото'],
    ['nev-dermoscopy', 'Когда стоит показать родинку врачу', 'Дерматоскопия'],
    ['mel-dermoscopy', 'Покажите родинку дерматологу', 'Дерматоскопия']
  ];
  for (const [name, title, capture] of cases) {
    await example(page, name).click();
    await expect(page.locator('#result-title')).toHaveText(title, { timeout: 15_000 });
    await expect(page.locator('#result-capture')).toHaveText(capture);
    if (name === 'mel-phone') await expect(page.locator('#details-metrics dd').first()).toHaveText('66%');
    await page.locator('#again-button').click();
  }

  const tensorCount = () => page.evaluate(() => window.tf.memory().numTensors);
  const baseline = await tensorCount();
  for (let repeat = 0; repeat < 3; repeat++) {
    await page.locator('#submit-button').click();
    await expect(page.locator('#result')).toBeVisible();
    expect(await tensorCount()).toBe(baseline);
    await page.locator('#again-button').click();
  }
});

test('смена режима отменяет незавершённый анализ', async ({ page }) => {
  let release;
  const held = new Promise(resolve => { release = resolve; });
  await page.route('**/models/phone/model.json*', async route => {
    await held;
    await route.continue();
  });
  try {
    await page.goto('/');
    await example(page, 'nev-phone').click();
    await expect(page.locator('#model-status')).toHaveText('Загружаем данные для анализа…');
    await page.locator('input[value="dermoscopy"]').check();
    await expect(page.locator('#submit-button')).toBeEnabled();
    await expect(page.locator('#result')).toBeHidden();
    release();

    await example(page, 'mel-dermoscopy').click();
    await expect(page.locator('#result-title')).toHaveText('Покажите родинку дерматологу', { timeout: 15_000 });
    await expect(page.locator('#result-capture')).toHaveText('Дерматоскопия');
  } finally {
    release();
  }
});

test('устаревшая загрузка примера не заменяет новый выбор', async ({ page }) => {
  let release;
  const held = new Promise(resolve => { release = resolve; });
  await page.route('**/examples/nev-phone.jpg', async route => {
    await held;
    await route.continue().catch(() => {});
  });
  try {
    await page.goto('/');
    await example(page, 'nev-phone').click();
    await expect(page.locator('#model-status')).toHaveText('Загружаем пример снимка…');
    await example(page, 'mel-dermoscopy').click();
    await expect(page.locator('#result-title')).toHaveText('Покажите родинку дерматологу', { timeout: 15_000 });
    release();
    await expect(page.locator('#result-capture')).toHaveText('Дерматоскопия');
  } finally {
    release();
  }
});

test('принимает корректный PNG меньше 1 КБ и сообщает об ошибке декодирования', async ({ page }) => {
  await page.goto('/');
  const file = page.locator('#photo');
  await file.setInputFiles(path.join(__dirname, 'solid-224.png'));
  await expect(page.locator('#submit-button')).toBeEnabled();
  await page.locator('#submit-button').click();
  await expect(page.locator('#result')).toBeVisible({ timeout: 15_000 });
  await expect(page.locator('#result-dimensions')).toHaveText('224 × 224 пикс.');
  await page.locator('#again-button').click();
  await file.setInputFiles({ name: 'broken.png', mimeType: 'image/png', buffer: Buffer.from('broken') });
  await page.locator('#submit-button').click();
  await expect(page.locator('#file-error')).toContainText('Снимок не открылся');
  await expect(page.locator('#result')).toBeHidden();
});
