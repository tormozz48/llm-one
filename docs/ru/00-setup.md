# Шаг 0. Каркас проекта и данные

## Что сделано

- TypeScript-проект, запуск через `tsx` (без отдельной сборки), проверка типов `tsc --noEmit`.
- Линтер `oxlint` и форматтер `oxfmt`. Всё вместе проверяет `npm run check`.
- Тензоры и автоматическое дифференцирование: `@tensorflow/tfjs` с WASM-бэкендом.
- Датасет: русская проза из общественного достояния (Пушкин, Лермонтов, Гоголь,
  Тургенев, Чехов, Толстой) из коллекции [RusLit](https://github.com/d0rj/RusLit).

## Архитектура: DDD + SOLID + ООП

Код разбит на слои. Зависимости направлены только внутрь: `cli → application → domain`,
`infrastructure` реализует интерфейсы домена.

```
src/
  domain/          чистая логика предметной области, без I/O и библиотек
    corpus/        Document, Corpus, CorpusStats, TextNormalizer, ports (интерфейсы)
  application/     сценарии использования (use cases), склеивают домен через интерфейсы
    corpus/        BuildCorpus
  infrastructure/  реализации интерфейсов: сеть, файлы, tfjs
    corpus/        RusLitDocumentSource, CachedDocumentSource, FileCorpusRepository
    tensor/        TensorBackend
  cli/             точки входа (composition root): создают объекты и связывают их
  config.ts        настройки проекта
```

Где видны принципы SOLID:

- **S**: каждый класс делает одно. `TextNormalizer` только чистит текст,
  `FileCorpusRepository` только хранит корпус.
- **O**: кэширование добавлено декоратором `CachedDocumentSource`, без правки
  `RusLitDocumentSource`.
- **L**: любой `DocumentSource` (сеть, кэш, в будущем локальная папка) подходит `BuildCorpus`.
- **I**: интерфейсы маленькие: `DocumentSource` и `CorpusRepository` по два метода.
- **D**: `BuildCorpus` зависит от интерфейсов из `domain/corpus/ports.ts`, а конкретные
  классы подставляет `cli/download-corpus.ts`.

## Почему tfjs + WASM

Нейросеть это в основном умножение матриц плюс градиенты для обучения. Писать
и то и другое с нуля на чистом JS медленно (это сделаем один раз, на скалярах, в шаге 3,
ради понимания). Для настоящей модели берём tfjs:

| бэкенд                 | matMul 256×256 на M1 |
| ---------------------- | -------------------- |
| `cpu` (чистый JS)      | ~36 мс               |
| `wasm` (SIMD + потоки) | ~1 мс                |

`@tensorflow/tfjs-node` (нативный TensorFlow) не используем: его установочный скрипт
блокируется npm 12, пакет не обновлялся с января 2025 и тянет уязвимые зависимости.

Ограничение WASM: у `tf.gather` нет градиента (нет ядра `UnsortedSegmentSum`).
Поэтому эмбеддинги будем делать как `oneHot(ids) × E`. Математически это то же самое:
умножение one-hot вектора на матрицу просто выбирает её строку.

## Данные

`npm run data` скачивает 158 произведений в `data/raw/` и склеивает их в `data/corpus.txt`
(~17 млн символов, 206 уникальных символов). Чистка минимальная: нормализация Unicode,
переводы строк, неразрывные пробелы. Пунктуацию и абзацы сохраняем, модель должна
их выучить. Папка `data/` не попадает в git.

## Команды

```bash
npm install
npm run check-backend   # скорость matMul и проверка autograd
npm run data            # скачать корпус
npm run check           # типы + линтер + форматирование
npm run format          # отформатировать код
```
