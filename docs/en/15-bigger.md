# Step 15. A bigger model

> **Chronology.** By number this step sits in the middle of the plan, but it was done last, after steps 18–23 (it was postponed until everything had been squeezed out of the small model). That is why the site shows stage 15 after 23, and why it is the newest entry in the changelog.

## How it went

By this point I had squeezed almost everything out of the small model. Its words were real, but there was no meaning between sentences, and I suspected the problem was no longer training but cramped space: the model simply had too few "neurons" (parameters) to hold more. Testing that was easy: take a model five times larger and train it the same way on the same data.

I picked 6 layers of width 384, that is 12.2 million parameters instead of 2.5. A training step became 3.7 times longer, and the whole run took about five hours. I halved the learning rate, reasoning that in a wider network the same step shifts the output more.

It was satisfying to watch the bigger model win at every stage, by 0.10 to 0.11 per character, and by step 7000 it already beat the small one at the end of its training. You could see it in the text too: real dialogues appeared, with "Prince" as a form of address and stage directions, and a paragraph kept to its topic. But facts were still missing, such as "Moscow is the capital of the Novgorod state". The model moved from "real words" to "plausible sentences", and meaning is still far off: it had seen only a third of the data it needs.

## The idea

Steps 18–23 squeezed almost everything out of the 2.5 M parameter model: the words became
real, but there is no meaning and no connection between sentences. This is a limit of
capacity, not of training. Let us check what a model 5 times larger gives with the same
recipe and the same amount of text.

## Size

Step time on M1 (WebGPU), 128 tokens × 32:

| shape                       | parameters | step time         |
| --------------------------- | ---------- | ----------------- |
| 4 layers × 192 (before)     | 2.54 M     | 0.25 s            |
| 6 layers × 320              | 8.9 M      | —                 |
| **6 layers × 384, 6 heads** | **12.2 M** | **~0.9 s**        |
| 8 layers × 384              | 15.7 M     | noticeably slower |

We chose 6 × 384: head size 64, like GPT-2. There are 4.8 times more parameters, and the
step is ~3.7 times longer: large matrices load the GPU better.

We took LR 2e-3 instead of 4e-3. In a wide network the gradient of each weight is a sum of
more terms, and the same LR shifts the output more. The heuristic is from μP (Yang et al.,
2022): the LR of hidden matrices is inversely proportional to the width, 4e-3 · 192/384 =
2e-3. We did not tune the LR separately for the large model.

## Recipe

The same as in step 23; only the shape and the LR changed:

```bash
npm run train-gpt -- steps=20000 layers=6 embed=384 heads=6 lr=2e-3 minlr=2e-4  # ~5 h
npm run finetune -- source=all ctx=256 steps=1000 from=data/checkpoints/gpt-bpe-ema   # ~15 min
#   copy gpt-bpe-finetune-ema, for example, to data/checkpoints/big-ctx256
npm run finetune -- ctx=256 from=data/checkpoints/big-ctx256                           # ~22 min
```

Both models see the same 82 million tokens. By the Chinchilla guideline (~20 tokens per
parameter) the large model needs ~240 million tokens, so it is undertrained more than the
small one. That would be ~17 hours on M1.

## Result: loss

`npm run evaluate`, loss per character, EMA weights:

| stage         | model  | literature | Wikipedia  | overall    |
| ------------- | ------ | ---------- | ---------- | ---------- |
| 20 000 steps  | 2.5 M  | 1.3040     | 1.1199     | 1.1491     |
|               | 12.2 M | **1.2031** | **1.0098** | **1.0405** |
| + context 256 | 2.5 M  | 1.2894     | 1.0952     | 1.1260     |
|               | 12.2 M | **1.1892** | **0.9874** | **1.0194** |
| + literature  | 2.5 M  | 1.2369     | 1.2232     | 1.2254     |
|               | 12.2 M | **1.1472** | **1.0938** | **1.1022** |

The large model is better by 0.10–0.11 per character at every stage. That is more than
all of steps 18–22 together gave (except training length). The forgetting of Wikipedia
during fine-tuning on literature is weaker in the large model: 0.99 → 1.09 versus
1.10 → 1.22. The capacity is enough for both styles.

Training progress (val, EMA, per character):

| step   | 2.5 M | 12.2 M |
| ------ | ----- | ------ |
| 12 500 | 1.193 | 1.086  |
| 18 000 | —     | 1.044  |
| 20 000 | 1.149 | 1.040  |

By step 7000 the large model (1.131) is already better than the small one at the end.

## Result: text

The share of words in the generated text that occur in the corpus at least 3 times (8
texts of 200 tokens, temperature 0.8, top-p 0.95):

| model             | 2.5 M | 12.2 M |
| ----------------- | ----- | ------ |
| after context 256 | 95.3% | 97.6%  |
| after literature  | 96.7% | 97.6%  |

There are even fewer invented words, but by this measure the models are already hitting a
ceiling. The difference is visible in the text itself. Prompt "Князь Андрей", seed 1, after
fine-tuning on literature:

2.5 M:

> – Что и на эдак! – сказал он, осторожно подскочил к лесу, улыбаясь, озарил его разом, и
> глаза ее угрожали.

12.2 M, without fine-tuning on literature:

> – Так вот в одном часу, – сказала Анна Андреевна, с небольшим окном камердинера залитым
> и радостным лицом. – Или, князь, не верю, не зайду, – сказал он, не соглашавшись со
> Станиславом и искажая на свою сторону. – Да, вот какое дело? – сказал он, нахмурясь.

12.2 M after literature, "Москва — столица":

> Москва — столица Новгородского государства. В городе жители давно не знали, что в
> городе есть река…

12.2 M without literature, the same prompt, a coherent paragraph in article style:

> Москва — столица республики. Это связано с тем, что по количеству населения в
> Казахстане экономика КНР была единственной в мире…

## Quality assessment

**What got better:**

- individual sentences often read as a whole: "сказал он, нахмурясь", "Да, вот какое
  дело?", "В городе жители давно не знали, что в городе есть река";
- the lines look like real dialogue: forms of address ("князь"), the speaker's name, a
  stage direction;
- the topic holds longer: the paragraph about Kazakhstan stays about the country,
  population and elections, and the article gets sections like "Семья", life dates,
  kinship.

**What remains:**

- there are no facts: "Москва — столица Новгородского государства", "экономика КНР в
  Казахстане";
- the connection between sentences is by topic, not by meaning; the story does not
  develop;
- gender and case are sometimes confused ("Князь Андрей была").

The model moved from "real words" to "plausible sentences". For coherent text it needs
even more parameters and, above all, more tokens: this model saw a third of the
recommended amount.

## What changes in the project

- `data/checkpoints/gpt-bpe-best` is the large model after fine-tuning on literature; it
  is what `npm run generate` uses.
- `config.gpt` stays the small model: it is for quickly testing ideas (14 minutes per run
  versus 5 hours).
