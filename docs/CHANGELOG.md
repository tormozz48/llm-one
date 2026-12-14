# История изменений

Новые записи сверху.

## 2026-12-14. Шаг 22: форма сети

- `train-gpt -- layers= embed= heads=`; kvHeads по умолчанию равен числу голов.
- 3 × 208: 1.3118 на символ (EMA), 4 × 192: 1.3064, 6 × 160: 1.3138, 8 × 144: 1.3189.
  Форма 4 × 192 остаётся.
- Без новых тестов (изменения только в CLI); всего 182.

## 2026-12-14. Шаг 21: подбор LR и батча

- `train-gpt -- steps= lr= minlr= warmup=`.
- LR 3e-3, 4e-3, 6e-3, спад до 2e-5, батч 64 при тех же токенах. Лучший LR 4e-3 → 4e-4:
  1.3104 на символ (EMA 1.3064) против 1.3184; он стал значением по умолчанию.
- Без новых тестов (изменения только в CLI и конфиге); всего 182.

## 2026-12-14. Шаг 20: контекст 256

- `train-gpt -- ctx=N batch=N`, `finetune -- ctx=N` (расширение контекста, токенов за шаг
  столько же), `evaluate -- ctx=N` (оценка на окнах короче контекста модели).
- Обучение с нуля на 256: общий loss 1.332 против 1.318 у базы. Расширение 128 → 256
  дообучением 500 шагов: 1.298 против 1.307 у контроля на 128.
- Без новых тестов (изменения только в CLI); всего 182.

## 2026-12-13. Шаг 19: дообучение на литературе

- `npm run finetune [-- steps= lr= from= source=]`: продолжает обучение на одном источнике
  (по умолчанию RusLit) со свежим AdamW и малым LR; `source=all` для контрольного прогона.
- `TokenDataset.splitRange`, `LoadDataset` отдаёт train и val каждого источника.
- Литература 1.448 → 1.339 на символ (1500 шагов, LR 3e-4); контроль с теми же шагами на всём
  корпусе 1.423. Википедия 1.294 → 1.480 (забывание).
- 1 новый тест (всего 182).

## 2026-12-13. Шаг 18: оценка по источникам и EMA весов

- `Corpus.sources` (диапазоны RusLit и Википедии), `data/corpus.sources.json`,
  `TokenDataset.valPart`, `LoadDataset` отдаёт val каждого источника.
- `npm run evaluate`: loss на символ по источникам на фиксированных 40 батчах × 16.
  База: RusLit 1.4478, Википедия 1.2940, общий 1.3184; повторный прогон совпал до 4-го знака.
- `WeightAverage` (EMA весов, decay 0.999), `ParallelTrainer.emaDecay`, чекпоинт `gpt-bpe-ema`,
  val EMA в логе `train-gpt`. Выигрыш 0.03 на символ в середине обучения, 0.0016 в конце.
- Шаги 18–23 добавлены в план. 4 новых теста (всего 181).

## 2026-12-13. Шаг 12: квантование int8 и int4

- `Quantizer` (absmax по группам, упаковка int4 по два в байт), `quantizeWeights`,
  `FileQuantizedModelRepository`; `npm run quantize`; `npm run generate -- --int8|--int4`.
- Чекпоинт 9.9 МБ: int8 2.8 МБ без потерь, int4 с группами по 32 1.6 МБ (+0.012 на символ),
  int4 с одним scale на тензор +0.164. Скорость генерации та же: tfjs распаковывает в float32.
- 6 новых тестов (всего 177).

## 2026-12-13. Шаг 11: grouped-query attention

- `kvHeads` в `MultiHeadAttention`, `TransformerBlock`, `GptSettings`, `config.gpt`;
  `npm run train-gpt -- kv=N`. Старые чекпоинты совместимы (при kvHeads = heads матрица qkv та же).
- Запросы группы ставятся друг под другом и умножаются на общую k/v-голову, без копирования
  кэша (`tile` ранга 5 не имеет градиента в tfjs).
- `bench-inference` показывает размер KV cache.
- 6 / 2 / 1 k/v-голов: кэш 768 / 256 / 128 КБ, val 1.326 / 1.343 / 1.336 на символ,
  скорость та же. По умолчанию остаётся 6.
- Шаг 15 отложен; 4 новых теста (всего 171).

## 2026-12-13. Шаг 14: больше данных

- Корпус: вся RusLit (проза, стихи, публицистика, 39 млн символов) + русская Википедия
  (шард parquet с Hugging Face, 210 млн символов): 249 млн символов, 76 млн BPE-токенов.
- `WikipediaDocumentSource` (чтение parquet через `hyparquet`), `CompositeDocumentSource`,
  `WikiArticleCleaner` (разделы ссылок, категории, заготовки, статьи-списки).
- `TextNormalizer` удаляет знаки ударения; `BuildCorpus` считает символы по источникам.
- BPE для больших текстов: обучение по выборке 60 млн символов, кодирование кусками в `Uint16Array`.
- Та же модель за 3000 шагов: разрыв train/val 0.27 → 0.06, но на литературе хуже
  (1.452 против 1.270 на символ): данные пригодятся модели побольше на шаге 15.
- 12 новых тестов (всего 167); dev-зависимость `hyparquet-writer` для теста parquet.

## 2026-12-13. Шаг 13: быстрое обучение

- `npm run profile-training`: разбивка времени шага (`StepTimings` в `lastStep`, время
  воркера в ответе) и время оценки loss.
- Оценка loss в GPU-воркере: `ParallelTrainer.loss`, порт `LossEvaluator`,
  `LossEstimator.estimateAsync`, `TrainModel` принимает оценщик. 55 с → 0.7 с на оценку.
- `crossEntropy` со своим градиентом (`tf.customGrad`) вместо `tf.losses.softmaxCrossEntropy`.
- Эмбеддинг через `gather` на WebGPU (градиент есть), oneHot остаётся на WASM.
- `globalNorm` циклом по индексу: 30 мс → 8 мс.
- Шаг с оценкой ~450 → ~235 мс (1.9×), полное обучение 19.6 → 13.7 мин, loss тот же (1.270).
- 5 новых тестов (всего 155).

## 2026-12-13. Шаг 10: детали как в Llama

- Слои: `RmsNorm`, `SwiGluFeedForward` (8C/3, кратно 64, без bias), `Linear` без bias,
  интерфейс `Norm` и фабрики `createNorm` / `createFeedForward`; `TransformerBlock`
  принимает `BlockOptions`.
- `GptModel`: настройки `norm`, `feedForward`, `tieEmbeddings` (выход `h · Eᵀ` без своей
  матрицы); по умолчанию GPT-2, поэтому старые чекпоинты читаются как раньше.
- `train-gpt` по умолчанию в Llama-стиле, `-- gpt2` и `-- untied` для сравнения.
- Результат на символ: RMSNorm + SwiGLU 1.254 против 1.266 (GPT-2 стиль); с tying
  1.270 при 2.54 млн параметров вместо 3.32 млн и ~300 мс на шаг вместо ~390.
- 6 новых тестов (всего 150).

## 2026-12-13. Шаг 9: инференс, KV-cache и top-p

- `domain/model`: `InferenceSession` и `CachingLanguageModel`. `GenerateText` читает
  подсказку один раз и дальше подаёт по токену; когда кэш полон, строит его заново из
  последней половины текста. Опция `{ cache: false }` для сравнения.
- `GptModel.startSession()`: KV-cache по слоям (`attendCached`, `applyCached`,
  `forwardCached`), сдвиг позиций для выученных позиций и RoPE, маска со сдвигом.
- `Sampler`: `topP` (nucleus sampling).
- `npm run bench-inference`: с кэшем 2.9 мс на токен против 44 мс без кэша на 256 токенах
  (15×), тексты совпадают. `generate` принимает top-p, по умолчанию 0.8 / 0.95.
- 9 новых тестов (всего 144).

## 2026-12-12. Шаг 8: свой BPE-токенизатор

- `domain/tokenizer`: `preTokenize` (слова с пробелом впереди, как в GPT-2), `BpeTrainer`
  (счётчики пар по уникальным словам, точечное обновление, куча), `BpeTokenizer`
  (слияния по рангу, кэш слов). Порты `Tokenizer`-независимые: `TokenizerTrainer`,
  `TokenizerRepository`; `CharTokenizerTrainer`.
- `FileTokenizerRepository` хранит char и bpe (`type`, `chars`, `merges`); старый файл
  читается как char.
- `PrepareDataset` принимает тренер токенизатора и считает символы на токен;
  `prepare-dataset` строит оба токенизатора (BPE 4000 за 15 с, 3.13 символа на токен).
- `train-gpt -- bpe|char` (по умолчанию bpe), печатает loss на символ; чекпоинты BPE в
  `data/checkpoints/gpt-bpe`. `generate -- --char` для символьной модели.
- GPT на BPE: **1.266** на символ против 1.453 на символах (3.3 млн параметров, ~390 мс/шаг).
- Подсказка по умолчанию без пробела в конце (ловушка одиночного пробела при BPE).
- 10 новых тестов (всего 135).

## 2026-12-12. Шаг 7: обучение всерьёз

- `domain/training`: свой `AdamW` (decoupled weight decay, состояние для продолжения),
  `WarmupCosineSchedule` и `ConstantSchedule`, `clipByGlobalNorm`, тип `Checkpoint` и порт
  `CheckpointRepository`.
- `ParallelTrainer` держит веса в `Float32Array`: среднее градиентов → clipping →
  LR по расписанию → AdamW → веса в модель главного потока. `lastStep` (lr, ‖g‖),
  `snapshot()`. tfjs-оптимизатор больше не используется.
- `FileCheckpointRepository`: `checkpoint.json` + float32-бинарники, атомарная запись.
- `train-gpt`: чекпоинт на каждой оценке и лучший в `-best`, `-- --resume`.
  Новый `npm run generate -- "текст" [температура] [токены]`.
- `TrainModel.execute` принимает `startStep` и ждёт асинхронный `onReport`.
- Та же модель, что в шаге 6: лучший val loss **1.453** против 1.534.
- 14 новых тестов (всего 125), включая продолжение с чекпоинта без отличий от
  непрерывного обучения.

## 2026-12-12. Шаг 6: RoPE

- `RotaryEmbedding`: таблицы cos/sin, поворот q и k по позиции (rotate half, base 10000),
  без обучаемых параметров. Подключается в `MultiHeadAttention` через `TransformerBlock`.
- `GptSettings.positional: 'learned' | 'rope'`; с RoPE таблица `positionEmbedding` не
  создаётся. `npm run train-gpt -- learned` для сравнения.
- Та же модель, что в шаге 5.2: val loss **1.534** против 1.573, на шаге 500 1.974 против
  2.200. Параметров 1 841 825. ~280 мс на шаг, ~16 минут.
- 8 новых тестов (всего 111), включая «score зависит только от разности позиций».

## 2026-12-12. Шаг 5.2: обучение на GPU через WebGPU в воркере

- Зависимости `webgpu` (Dawn для Node) и `@tensorflow/tfjs-backend-webgpu`.
- `TensorBackend('webgpu')` и `TensorBackend.webgpuAvailable()`; бэкенд воркеров задаётся в
  `ParallelTrainer.create(..., { backend })`. Главный поток остаётся на WASM.
- `TfjsLanguageModel.gradients()` асинхронный (`await data()`), как требует GPU.
- Замеры: на GPU быстрее всего 1 воркер (GPT 125 тыс.: 37 мс на шаг против 186 у 4 CPU-воркеров).
- `train-gpt` теперь: 4 блока × 6 голов, C = 192, контекст 128, 1.87 млн параметров,
  3000 шагов, ~14 минут. Val loss **1.573** (было 2.008).
- Тест WebGPU сверяет обновления с однопоточным `TfjsTrainer`; в CI без GPU пропускается.

## 2026-12-12. Шаг 5.1: data-parallel обучение на worker_threads

- `ParallelTrainer`: батч режется на части (`Batch.split`), воркеры считают градиенты
  частей параллельно, главный поток усредняет их и делает шаг Adam.
- `GradientWorker` + `gradient-worker.ts`: отдельный поток со своим tfjs и копией модели,
  которую строит `ModelSpec`. `TfjsLanguageModel` получил `getWeights`, `setWeights`,
  `gradients`.
- `ModelTrainer.step` может быть асинхронным, `TrainModel.execute` стал `async`.
- Замер: 4 воркера дают ~2.7–3× (GPT 125 тыс.: 554 → 208 мс на шаг), 8 не быстрее 4.
  `train-gpt` с `workers: 4`: те же loss (val 2.008), ~6 минут вместо ~16.
- Проверено, что многопоточная сборка tfjs-WASM в Node не запускается, а WebGPU
  ускоряет шаг в 12–32 раза (оставлено как вариант в открытых вопросах плана).
- 9 новых тестов (всего 102), включая совпадение весов с однопоточным `TfjsTrainer`.

## 2026-12-12. Шаг 5: блок трансформера, маленький GPT

- Слои в `infrastructure/model/layers`: `Linear`, `LayerNorm`, `MultiHeadAttention`
  (общая проекция QKV, головы, каузальная маска), `FeedForward` (C→4C→C, GELU),
  `TransformerBlock` (pre-norm, residual), `Initializer` с seed.
- `GptModel`: эмбеддинги токенов и позиций, N блоков, финальный LayerNorm, выходной слой;
  `attentionMaps()` по всем слоям и головам.
- 2 блока × 4 головы, C = 64, 124 961 параметр, 1500 шагов: val loss **2.008** (одна голова
  2.50, биграмма 2.60). Появились настоящие слова. Головы 1-го блока смотрят на 1–2 символа
  назад, 2-го на 5–6.
- Найдено узкое место: WASM в Node однопоточный, `BatchMatMul` занимает почти всё время,
  ~0.6 с на шаг. Вынесено в открытые вопросы плана.
- 15 новых тестов (всего 93), включая каузальность блока и тождественность блока с нулевыми
  выходными проекциями.
- `npm run train-gpt` (~16 минут).

## 2026-12-11. Шаг 4: self-attention, одна голова

- `SingleHeadAttentionModel`: эмбеддинги токенов и позиций, Q/K/V, scaled dot-product
  с аддитивной каузальной маской, выходная проекция в логиты; `attentionWeights()` для
  визуализации. 36 992 параметра, контекст 64.
- Обучение 2000 шагов (Adam 3e-3, батч 32×64): val loss **2.503** против 2.60 у биграммы.
  ~140 мс на шаг, ~5 минут.
- Наблюдение: голова в основном смотрит на текущий символ, потому что без residual-связи
  ей приходится нести его к выходу. Мотивация для residual и multi-head в шаге 5.
- 7 новых тестов (всего 78), включая каузальность и задачу, нерешаемую биграммой.
- `npm run train-attention`.

## 2026-12-11. Шаг 3: свой autograd на скалярах

- `Value`: скаляр с графом вычислений, операции `+ * pow exp log tanh relu` (и `- /` через
  них), `backward()` с итеративной топологической сортировкой (граф глубиной 100 000 ок).
- `crossEntropy` на `Value`, `Neuron`/`Layer`/`MLP`, `ScalarMlpModel` + `ScalarSgdTrainer`
  реализуют те же `LanguageModel`/`ModelTrainer`, `TrainModel` переиспользован без изменений.
- Градиенты нейрона совпадают с численными и с tfjs до 1e-6.
- Обучение на алфавите из 11 символов + `<unk>`: с ln 12 = 2.485 до ~1.95 за ~200 шагов,
  это потолок биграммы (1.948). ~35 мс на шаг из 64 позиций.
- 21 новый тест (всего 71). `npm run autograd-demo` (~30 с).

## 2026-12-06. Тесты ядра

- Тесты на встроенных `node:test` и `node:assert/strict`, без сторонних библиотек. Файлы
  `*.test.ts` рядом с кодом, запуск `npm test` (через `node --import tsx --test`).
  Покрытие `npm run test:coverage`: ~100% строк по всем модулям, кроме сетевого
  `RusLitDocumentSource` (он не тестируется, чтобы не ходить в сеть).
- Фейки доменных портов для тестов use cases: `src/testing/fakes.ts`.
- `npm test` добавлен в CI и в `npm run check`.
- Тесты нашли баг: две `BigramModel` нельзя было создать в одном процессе из-за
  фиксированного имени tfjs-переменной. Имя убрано.

## 2026-12-06. Шаг 2: биграммная модель

- Интерфейсы `LanguageModel` и `ModelTrainer`, `LossEstimator`, `Sampler` (температура, top-k).
- `CountingBigramModel` (подсчётом): val loss 2.602, это потолок для биграммы.
- `BigramModel` на tfjs (таблица V×V) + `TfjsTrainer` (Adam, lr 0.1): старт 5.081 = ln 161,
  за ~200 шагов доходит до ~2.61. ~45–50 мс на шаг (батч 32×64), 1000 шагов ~50 с.
- `TfjsLanguageModel`: общая база для tfjs-моделей (loss, `nextTokenLogits`, `embed` через
  one-hot). Число тензоров между шагами не растёт.
- `npm run train-bigram`. Текст похож на русский по буквам, но без слов: контекст 1 символ.

## 2026-12-06. Шаг 1: символьный токенизатор, train/val и батчи

- Интерфейс `Tokenizer` и `CharTokenizer`: словарь из 161 токена (160 символов с частотой
  50+ и `<unk>`), в `<unk>` ушло 417 символов из 17 млн. Словарь в `data/tokenizer.json`.
- `TokenDataset.split`: каждый 10-й кусок по 100 000 токенов в validation
  (train 15 382 998, val 1 700 000).
- `TokenDataset.sampleBatch` с сидированным `Random`: x и y сдвинуты на 1 токен.
- `npm run prepare-dataset` (~2 с).

## 2026-12-06. Настройки gh

- `.claude/settings.json`: разрешён `env -u GH_TOKEN gh pr create` без подтверждения.
- В `AGENTS.md` записан обход недействительного `GH_TOKEN` в окружении сессии.

## 2026-12-06. Инфраструктура (0.1)

- CI на GitHub Actions: `npm run lint` на каждый PR и push в `main`.
- `AGENTS.md` с основным контекстом, `CLAUDE.md` ссылается на него.
- Skills в `.claude/skills/`: `implement-step` (порядок работы над шагом), `tfjs-wasm`
  (особенности tfjs на WASM).
- План (`docs/PLAN.md`) и эта история теперь в репозитории.

## 2026-12-06. Шаг 0: каркас и данные (PR #1)

- TypeScript + tsx, `npm run check` = tsc + oxlint + oxfmt.
- `@tensorflow/tfjs` + WASM: matMul 256×256 ~0.9 мс на M1, autograd проверен.
  `tfjs-node` отвергнут; у `tf.gather` на WASM нет градиента, эмбеддинги через one-hot × матрица.
- Слои DDD: `domain/corpus`, `application/corpus/BuildCorpus`, `infrastructure`, `cli`.
- `npm run data`: 158 произведений, 17 082 998 символов, 206 уникальных. Среди редких
  символов есть мусор (управляющие коды, «ѣ»), чистим в шаге 1.
