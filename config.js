/* Настройки ДермаСкрин для браузерной версии.
   Все пороги взяты из артефактов обучения в model/experiments/ и зафиксированы
   до просмотра тестовой части; в браузере они только применяются, не подбираются. */
window.DERMASCREEN = {
  version: '2.0',
  maxFileBytes: 15 * 1024 * 1024,
  formats: ['image/jpeg', 'image/png', 'image/webp'],
  models: {
    // Дерматоскопия: бинарный классификатор «высокий риск» (mel + bcc + akiec).
    // Обучен на HAM10000 (grouped v2), выбран на валидации, тест не трогался.
    dermoscopy: {
      url: 'models/mel4/model.json',
      threshold: 0.6230511665344238,
      checkpoint: 'skin_model_experiment.keras',
      sha256: 'ba616bdf4b19ca4c90c91b2420abf54909f485e3f8ba637d4d4adc8b82eeafdb',
      trainedOn: 'HAM10000 · дерматоскопия · 10 015 снимков',
      stats: 'на отложенном тесте: 134 из 223 меланом, 157 из 1 610 ложных сигналов'
    },
    // Обычное фото: 6-классовая модель (MEL, BCC, SCC, ACK, NEV, SEK).
    // Обучена на PAD-UFES-20 (клинические фото с телефона), фолд 0.
    photo: {
      url: 'models/phone/model.json',
      thresholds: {
        melanoma: 0.5725840330123901,
        otherCancer: 0.7002955973148346
      },
      classes: ['MEL', 'BCC', 'SCC', 'ACK', 'NEV', 'SEK'],
      checkpoint: 'multiclass_fold_0_fine_epoch-5.keras',
      sha256: '76f035acad325225a8fc9b6f09272dc038f69f22384d8636ddd19154ab324ca5',
      trainedOn: 'PAD-UFES-20 · фото с телефона · 2 271 снимок',
      stats: 'чувствительность к меланоме ниже, чем у дерматоскопической модели; ' +
             'примерно в 8–10% случаев модель ошибочно отмечает доброкачественное образование'
    }
  }
};
