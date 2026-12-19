# Evaluation prompt set

`prompts.jsonl` holds the 60 bilingual prompts used for the LLM-as-a-judge comparison and the
automatic response-language check. There are six groups of 10:

| id prefix | task | input language | expected answer language |
|---|---|---|---|
| `qa-ur-01..10` | open question answering | Urdu | Urdu |
| `qa-en-01..10` | open question answering | English | English |
| `sum-ur-01..10` | summarization of a 110–190 word passage | Urdu | Urdu |
| `sum-en-01..10` | summarization of a 110–190 word passage | English | English |
| `tr-enur-01..10` | translation | English | Urdu |
| `tr-uren-01..10` | translation | Urdu | English |

## How the items were written

Every item was written by hand for this project. None was taken from a public benchmark or from
any dataset used in CPT or SFT. Short everyday sentences may of course resemble text found
elsewhere, but no item was copied from a source. The QA
questions cover geography, science, history, everyday arithmetic and Pakistani/South Asian topics,
and include a few short "why/how" explanations. The Urdu and English QA sets cover similar ground
at similar difficulty, but they are not translations of each other. We chose only facts that are
stable and easy to check, and avoided anything that changes over time or is disputed. Each
summarization passage is original text on a different kind of topic (news report, science
explainer, history, health advice, short story, economics, technology, sport, environment,
education). Every passage has a clear main point, so a 1–3 sentence reference summary is well
defined. The translation sources run from simple everyday sentences up to sentences with idioms,
times, dates, prices and formal register. The wording of the instructions varies a little from
item to item, so a model cannot pass by matching one fixed template. All Urdu is standard Urdu
script, written with Urdu-specific code points (ی ک ہ ے) and never their Arabic look-alikes.

## Difficulty

The models under test are small (0.5B parameters), so every group runs from easy items that
should separate a model that follows instructions from one that only continues text (e.g. the
capital of Pakistan, a one-line translation) up to moderately hard items. The harder items need
a multi-step answer, exact numbers, idioms that must not be translated literally (e.g. "a piece
of cake", "ٹانگ اڑانا", "امیدوں پر پانی پھرنا") or a length limit ("in one sentence"). The aim
is for the scores to separate the models rather than all of them passing or all of them failing.

## Format

One JSON object per line, UTF-8:

```json
{"id": "qa-ur-01", "task": "qa|summarization|translation", "lang_in": "ur|en", "expected_lang": "ur|en",
 "prompt": "<full user message>", "reference": "<gold answer>", "notes": "<judging hints>"}
```

`prompt` is the complete user message, sent to the models exactly as written. For summarization
and translation it is the instruction, a blank line, and then the passage or source text.
`reference` is a gold answer: for QA, a one- or two-sentence correct answer; for summarization,
a reference summary; for translation, a careful reference translation. `notes` is for the judge.
It lists the key facts or points an answer must contain, other answers that are also acceptable
(e.g. 212 °F, or "میڈیکل اسٹور" vs "فارمیسی") and common mistakes to mark down.
