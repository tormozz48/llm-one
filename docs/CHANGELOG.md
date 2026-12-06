# История изменений

Новые записи сверху.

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
