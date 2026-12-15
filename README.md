# llm-one

Маленькая GPT-подобная модель для генерации русского текста, написанная с нуля
на TypeScript (Node.js) шаг за шагом, чтобы разобраться в устройстве современных LLM.

## Шаги

Полный план и статус: [docs/PLAN.md](docs/PLAN.md). История: [docs/CHANGELOG.md](docs/CHANGELOG.md).

0. [Каркас проекта и данные](docs/ru/00-setup.md)
1. [Символьный токенизатор, train/val и батчи](docs/ru/01-tokenizer.md)
2. [Биграммная модель: softmax, cross-entropy, обучение, генерация](docs/ru/02-bigram.md)
3. [Свой autograd на скалярах](docs/ru/03-autograd.md)
4. [Self-attention: одна голова внимания](docs/ru/04-attention.md)
5. [Блок трансформера: маленький GPT](docs/ru/05-gpt.md)
   - 5.1. [Обучение на нескольких ядрах: worker_threads](docs/ru/05.1-parallel.md)
   - 5.2. [Обучение на GPU: WebGPU в воркере](docs/ru/05.2-webgpu.md)
6. [RoPE: позиции через вращение](docs/ru/06-rope.md)
7. [Обучение всерьёз: AdamW, расписание LR, clipping, чекпоинты](docs/ru/07-training.md)
8. [Свой BPE-токенизатор](docs/ru/08-bpe.md)
9. [Инференс: KV-cache и top-p](docs/ru/09-inference.md)
10. [Детали как в Llama: RMSNorm, SwiGLU, weight tying](docs/ru/10-llama.md)
11. [Быстрое обучение: профилирование и узкие места](docs/ru/13-fast-training.md)
12. [Больше данных: литература и Википедия](docs/ru/14-corpus.md)
13. [Grouped-query attention](docs/ru/11-gqa.md)
14. [Квантование int8 и int4](docs/ru/12-quantization.md)
15. [Честная оценка по частям корпуса и EMA весов](docs/ru/18-eval-ema.md)
16. [Дообучение на литературе](docs/ru/19-finetune.md)
17. [Контекст 256](docs/ru/20-context.md)
18. [Подбор LR и батча](docs/ru/21-tuning.md)
19. [Форма сети при том же числе параметров](docs/ru/22-shape.md)
20. [Длинное обучение и оценка текста](docs/ru/23-long-run.md)
21. [Модель побольше: 12 млн параметров](docs/ru/15-bigger.md)
