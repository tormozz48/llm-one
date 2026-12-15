# Step 23. Long training with the best settings

## How it went

This was the step all the previous ones had been leading to: gathering everything that worked into one long run. Twenty thousand steps instead of three thousand, then the context extension, then fine-tuning on literature. Training took about an hour and a half, and I glanced at the log from time to time. Once the run was interrupted at step 14,000, and I simply resumed from the saved point.

What surprised me most was that almost all of the gain came not from some clever trick but from how long it trained: the error fell by 0.157 per character. It turned out that at three thousand steps the model had been badly undertrained, it just had not been given enough text. The context extension and the fine-tuning added their share, and in total the error on literature dropped from 1.448 to 1.237 without making the model bigger.

But the nicest part was not the number but the text. Before, nearly every sixth word was made up, like "Моакинович", while now 96.7% of the words are real. Dialogue with dashes appeared, and phrases like "кроткий денщик" (a meek orderly).

There is still no meaning in the text, though: characters change every sentence, and Moscow turns out to be the capital of a nonexistent district. That is normal for 2.5 million parameters. This is where the project stands now: the model firmly handles the form of Russian, and the next big step is a model 5 to 10 times larger.

## The recipe

Everything that worked in steps 18–22, together. The model size is unchanged: 4 layers ×
192, 2.54M parameters.

1. **20,000 steps** on the whole corpus instead of 3000 (82M tokens, a bit more than one
   epoch), LR 4e-3 → 4e-4 (step 21), weight EMA (step 18). ~85 min.
2. **Context extension to 256**: 1000 steps on the whole corpus, LR 3e-4 (step 20). ~5 min.
3. **Fine-tuning on literature**: 1500 steps, LR 3e-4, context 256 (step 19). ~6 min.

Each next stage starts from the EMA weights of the previous one.

```bash
npm run train-gpt -- steps=20000
npm run finetune -- source=all ctx=256 steps=1000 from=data/checkpoints/gpt-bpe-ema
#   copy gpt-bpe-finetune-ema to, for example, data/checkpoints/ctx256
npm run finetune -- ctx=256 from=data/checkpoints/ctx256
```

Training was interrupted at step 14,000 and continued from a checkpoint (`-- --resume`);
after resuming, the EMA starts over.

## Result: loss

`npm run evaluate`, loss per character:

| model                                 | literature | Wikipedia  | overall    |
| ------------------------------------- | ---------- | ---------- | ---------- |
| step-18 baseline: 3000 steps, LR 2e-3 | 1.4478     | 1.2940     | 1.3184     |
| 3000 steps, LR 4e-3, EMA (step 21)    | 1.4353     | 1.2821     | 1.3064     |
| 20,000 steps, EMA                     | 1.3040     | 1.1199     | 1.1491     |
| + context 256                         | 1.2894     | **1.0952** | **1.1260** |
| + fine-tuning on literature           | **1.2369** | 1.2232     | 1.2254     |

The main gain came from the training length: −0.157 per character. At 3000 steps the model
was heavily undertrained: 12M tokens for 2.5M parameters, while the Chinchilla guideline is
~20 tokens per parameter, i.e. ~50M. The context extension added −0.023, and fine-tuning on
literature another −0.053 on literature (with Wikipedia forgetting, as in step 19).

In total, on literature 1.448 → 1.237 (−0.21), overall 1.318 → 1.126 (−0.19), without making
the model bigger. The step-13 model, trained only on classics, gave 1.270 with a different
tokenizer.

## Result: text

Loss compares models well, but it does not tell what the text looks like. Two simple
measures.

**Share of real words.** We generated 8 texts of 200 tokens each (temperature 0.8,
top-p 0.95) and counted what share of words appears in the corpus at least 3 times:

| model                       | share of real words |
| --------------------------- | ------------------- |
| step-18 baseline            | 84.6%               |
| 20,000 steps + context 256  | 95.3%               |
| + fine-tuning on literature | 96.7%               |

The baseline invented every sixth word ("Моакинович", "астерифтах", "долинуматы"). Now one
word in 25–30 is invented.

**Examples.** Prompt, seed 1, `npm run generate -- "prompt" 0.8 150 0.95 --from=... --seed=1`.

Step-18 baseline, "Князь Андрей":

> Князь Андрей Моакинович Станислав (1928—2001) Однако было достоверно не менее в Калуге
> и в августе 2008 года, имея монета в апреле 2019 года. Непосредственно, в котором
> определяются два видного значения, в основном, картины и астерифтах…

After step 23 (with fine-tuning on literature), the same prompt:

> Князь Андрей прозведал ей. Я стал до нее радостно, и он, запыхав, дотронулся до речки,
> который, видя это дело, стал пожимать с собой… – Что и на эдак! – сказал он, осторожно
> подскочил к лесу, улыбаясь, озарил его разом, и глаза ее угрожали. – Что вы думаете? –
> перебил он, взглядывая на его дверь…

"Москва — столица":

> Москва — столица заблуждения... — Да, брат, — пробормотал он, — робко! — Просьба кроткая!
> — произнес наконец кроткий денщик.

Without fine-tuning on literature the model writes in Wikipedia style:

> Москва — столица Табдаганского района. Биография…

## Quality assessment

**What works:**

- words are almost always real, and endings agree with their neighbors ("осторожно
  подскочил", "кроткий денщик", "перебил он");
- the shape of the text: dialogues with dashes and remarks like "сказал он", "пробормотал
  он"; for articles, dates, parentheses, "Биография" sections; poems have short lines;
- the style is set by the prompt and the fine-tuning: after literature it is 19th-century
  prose, without it an encyclopedia.

**What does not work:**

- there is no meaning even at the sentence level: "дотронулся до речки", "стал пожимать с
  собой";
- there is no coherence between sentences: the character, place, and topic change every
  phrase; "Князь Андрей" does not turn into Bolkonsky;
- there are no facts: "Москва — столица Табдаганского района";
- pronouns and genders get mixed up ("он… глаза ее угрожали").

This is expected for 2.5M parameters: the model has learned short-range morphology and
syntax, and its capacity is not enough for meaning and long-range links. From here loss
falls slowly without growing the model: the next big step is a model 5–10× larger (step 15)
and more training steps.

## Code

```
src/cli/generate.ts   -- --from=checkpoint directory, --seed=N for reproducible examples
src/cli/gptFiles.ts   loadBestGpt(kind, bits, from)
```

`data/checkpoints/gpt-bpe-best` is now the final step-23 model (with fine-tuning on
literature); `npm run generate` uses it.
