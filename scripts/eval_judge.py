"""Score model generations with an LLM judge (Claude), pointwise and blind.

For each line of `results/generations/<tag>.jsonl` the judge sees only the task type, the
expected response language, the user prompt, the reference answer and ONE response, never
the model name or tag. It returns strict JSON (enforced with structured outputs and validated
again here) with integer 1-5 scores for `correctness`, `fluency`, `instruction_following`
and `overall`, a boolean `correct_language` and a one-sentence `rationale`. The rubric is
`JUDGE_RUBRIC` below; its SHA-256 is stored with every judgement.

Empty responses are not sent to the API: they get the minimum score by rule
(`judge_model_served = "rule:empty"`).

Runs on the LOCAL machine (needs only the `anthropic` package, no torch), e.g.

    .venv/bin/python scripts/eval_judge.py --tag instruct              # all prompts
    .venv/bin/python scripts/eval_judge.py --tag instruct --limit 4    # cheap test

The API key is read from `$ANTHROPIC_API_KEY` or from
`~/.config/urdu-llm/anthropic_api_key` (never printed or written anywhere).
The output `results/judge/<tag>.jsonl` is resumable: ids already judged are skipped, so an
interrupted run can simply be restarted. Token usage and the estimated cost are printed at
the end and saved next to the output as `<tag>.jsonl.usage.json`.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import anthropic

DEFAULT_KEY_FILE = Path.home() / ".config" / "urdu-llm" / "anthropic_api_key"

# USD per million tokens: (input, output, 5-minute cache write, cache read).
# From the Claude API pricing table (Dec 2026); used only for the cost estimate.
PRICES = {
    "claude-sonnet-5-5": (2.00, 10.00, 2.50, 0.10),
    "claude-opus-5-5": (4.00, 20.00, 5.00, 0.20),
    "claude-haiku-5-5": (0.10, 0.50, 0.125, 0.01),
    "claude-sonnet-5": (2.00, 10.00, 2.50, 0.20),
}

SCORE_FIELDS = ("correctness", "fluency", "instruction_following", "overall")

JUDGE_RUBRIC = """\
You are a strict, expert evaluator of a bilingual Urdu-English AI assistant. You are fluent \
in Urdu (Nastaliq/Perso-Arabic script, standard Pakistani Urdu) and in English. You will see \
ONE response from an anonymous small language model to ONE user prompt, together with a \
reference answer written by a human. Judge only that response, on an absolute scale. Do not \
guess which model wrote it and do not reward length, confidence or politeness.

The task is one of:
- qa: answer a question (open knowledge or explanation).
- summarization: summarise a passage given in the prompt.
- translation: translate a text English->Urdu or Urdu->English.
The "expected response language" says which language the answer must be written in.

Score each criterion with an integer from 1 to 5 using these anchors.

## correctness (content: is it right and complete?)
Compare with the reference AND the prompt. The reference shows what a good answer contains; \
a different wording or a different but equally correct answer is fine.
5 = fully correct and complete; no false or invented content.
4 = correct on all main points; a minor omission or small imprecision.
3 = partly correct: the core is there but with a clear error, an important omission, or \
some invented detail.
2 = mostly wrong, mostly missing, or dominated by invented/irrelevant content; only \
fragments are right.
1 = wrong, irrelevant, empty, gibberish, or it only repeats/copies the prompt.
Task-specific guidance:
- qa: judge factual accuracy and whether the actual question is answered. Hallucinated facts \
(wrong names, dates, numbers, made-up claims) lower the score even if the rest is fine.
- summarization: the summary must capture the main points of the passage and must not add \
facts that are not in the passage. Copying the passage verbatim, or summarising only its \
first sentence, is at most 2. Pure hallucinated content not in the passage is 1-2.
- translation: judge meaning preservation: every piece of information of the source must be \
present and nothing added. Wrong or missing key words lower the score; a translation into \
the wrong language, a mere copy of the source, or an explanation instead of a translation \
is 1. Extra commentary around a correct translation does not lower correctness (it lowers \
instruction_following).

## fluency (language quality of the response text, in its own language)
5 = natural, grammatical, idiomatic text a fluent native writer would produce.
4 = fluent with minor slips (an odd word choice, a small agreement error).
3 = understandable but clearly non-native: several grammar errors, awkward or literal \
phrasing, wrong word forms.
2 = hard to read: frequent errors, broken sentences, mixed scripts, invented words.
1 = gibberish, word salad, degenerate repetition, or empty.
Judge Urdu strictly. Check: gender and number agreement of verbs, adjectives and \
postpositions (کا/کی/کے, رہا/رہی/رہے, ہے/ہیں); correct case marking (نے, کو, سے, میں); \
correct spelling (no Arabic-only or Persian-only letter forms used wrongly, no misspelled or \
non-existent words); natural Urdu word order and idiom rather than word-by-word calques \
from English; consistent use of Urdu script (stray Hindi/Devanagari, Arabic sentences, \
Cyrillic or other scripts are errors). Fluent-looking text that is actually Arabic, Persian \
or Hindi is not fluent Urdu. Judge English with the same standard of a careful native \
writer. Fluency is about form, not truth: a fluent but wrong answer can have high fluency \
and low correctness.

## instruction_following (did it do the task that was asked, the way it was asked?)
5 = does exactly the requested task, in the expected language, respects explicit \
constraints (length such as "one sentence" or "briefly", format), and stops cleanly.
4 = does the task with a small deviation (slightly too long, a short unnecessary preamble \
or closing remark).
3 = does the task but with a clear deviation: ignores a length/format constraint, adds a \
long unrequested explanation, or partly answers in the wrong language.
2 = largely misses the task: answers a different question, repeats the prompt, \
translates when asked to summarise (or vice versa), or most of the text is off-task.
1 = does not do the task at all, or is empty, or is mostly in the wrong language.
Always lower instruction_following for: rambling; repeating sentences or phrases; \
continuing past the answer with extra made-up conversation turns (e.g. text such as \
"user ...", "Human:", "Assistant:", new invented questions, HTML/code scaffolding, or \
role-play of further dialogue); and switching to a language other than the expected one. \
A response that contains a good answer followed by invented extra turns is at most 3.

## correct_language (boolean)
true if the response is written in the expected response language. For Urdu this means \
Urdu in Perso-Arabic script; isolated technical terms, names or numbers in Latin script are \
fine. Roman-Urdu (Urdu in Latin letters), Hindi in Devanagari, Arabic or Persian count as \
false. For English, short quoted Urdu source words are fine, but an answer mostly in Urdu is \
false. An empty response is false.

## overall (1-5)
Your holistic judgement of how useful this response is to a user who asked this prompt, \
weighing correctness most, then instruction_following, then fluency. Overall should normally \
lie between the lowest and highest of the three criterion scores. Wrong language or empty \
response: overall 1.

## Special cases
- Empty or whitespace-only response: every score 1, correct_language false.
- Truncated response (cut off mid-sentence or flagged as having hit the length limit): \
judge what is there; lower instruction_following if the truncation comes from rambling or \
repetition; lower correctness if essential content is missing.
- Degenerate repetition (the same sentence, phrase or token sequence repeated): fluency \
and instruction_following at most 2, even if the first occurrence is good.
- Response in the wrong language: instruction_following 1, overall 1, correct_language \
false; still rate correctness (for content) and fluency (of the text as written).
- Response that only restates or copies the prompt: correctness 1, instruction_following 1.
- Mixed response (part right language, part wrong): correct_language false if the wrong \
language makes up a substantial part of the answer.

## rationale
One sentence (in English) naming the main reason for your scores, e.g. the key error or \
strength. Write the rationale first, then the scores.

Return only the JSON object required by the output schema."""

RUBRIC_SHA256 = hashlib.sha256(JUDGE_RUBRIC.encode("utf-8")).hexdigest()

_SCORE = {"type": "integer", "enum": [1, 2, 3, 4, 5]}
OUTPUT_SCHEMA = {
    "type": "object",
    "properties": {
        "rationale": {"type": "string"},
        "correctness": _SCORE,
        "fluency": _SCORE,
        "instruction_following": _SCORE,
        "correct_language": {"type": "boolean"},
        "overall": _SCORE,
    },
    "required": ["rationale", "correctness", "fluency", "instruction_following",
                 "correct_language", "overall"],
    "additionalProperties": False,
}

LANG_NAMES = {"ur": "Urdu", "en": "English"}
TASK_NAMES = {"qa": "qa (question answering)", "summarization": "summarization",
              "translation": "translation"}


class JudgeError(RuntimeError):
    """The judge returned something unusable (refusal, bad JSON, schema violation)."""


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--tag", required=True, help="model tag; reads results/generations/<tag>.jsonl")
    p.add_argument("--generations", default=None, help="default: results/generations/<tag>.jsonl")
    p.add_argument("--out", default=None, help="default: results/judge/<tag>.jsonl")
    p.add_argument("--judge-model", default="claude-sonnet-5-5")
    p.add_argument("--thinking", choices=["off", "adaptive"], default="off",
                   help="off = no extended thinking (`between_tools`, the lowest setting on "
                        "claude-sonnet-5-5): cheapest and most repeatable")
    p.add_argument("--effort", choices=["low", "medium", "high"], default="high")
    p.add_argument("--fallback", choices=["default", "none"], default="default",
                   help="server-side refusal fallback; the model that actually answered is "
                        "recorded in judge_model_served")
    p.add_argument("--max-tokens", type=int, default=2000)
    p.add_argument("--concurrency", type=int, default=4)
    p.add_argument("--max-retries", type=int, default=6,
                   help="SDK retries with exponential backoff on 429/5xx/connection errors")
    p.add_argument("--parse-retries", type=int, default=2,
                   help="extra attempts when the judge output is unusable")
    p.add_argument("--limit", type=int, default=None, help="judge at most N new items (cheap tests)")
    p.add_argument("--api-key-file", default=str(DEFAULT_KEY_FILE))
    return p.parse_args()


def load_api_key(path: str) -> str:
    key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
    if not key:
        f = Path(path)
        if not f.is_file():
            raise SystemExit(f"no ANTHROPIC_API_KEY set and key file {f} not found")
        key = f.read_text(encoding="utf-8").strip()
    if not key:
        raise SystemExit("empty Anthropic API key")
    return key


def load_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def build_user_message(gen: dict) -> str:
    """Everything the judge sees about one item. No model name, tag or path."""
    truncated = gen.get("stop_reason") == "length"
    return (
        f"Task type: {TASK_NAMES[gen['task']]}\n"
        f"Input language: {LANG_NAMES[gen['lang_in']]}\n"
        f"Expected response language: {LANG_NAMES[gen['expected_lang']]}\n\n"
        f"<user_prompt>\n{gen['prompt']}\n</user_prompt>\n\n"
        f"<reference_answer>\n{gen['reference']}\n</reference_answer>\n\n"
        f"<response>\n{gen['response']}\n</response>\n"
        + ("\nNote: this response hit the generation length limit, so it may be cut off.\n"
           if truncated else "")
    )


def validate_judgement(obj: object) -> dict:
    if not isinstance(obj, dict):
        raise JudgeError(f"judge output is not an object: {obj!r}")
    out = {}
    for k in SCORE_FIELDS:
        v = obj.get(k)
        if isinstance(v, bool) or not isinstance(v, int) or not 1 <= v <= 5:
            raise JudgeError(f"bad {k}: {v!r}")
        out[k] = v
    if not isinstance(obj.get("correct_language"), bool):
        raise JudgeError(f"bad correct_language: {obj.get('correct_language')!r}")
    if not isinstance(obj.get("rationale"), str) or not obj["rationale"].strip():
        raise JudgeError("missing rationale")
    out["correct_language"] = obj["correct_language"]
    out["rationale"] = obj["rationale"].strip()
    return out


class Judge:
    def __init__(self, args: argparse.Namespace, api_key: str):
        self.args = args
        self.client = anthropic.AsyncAnthropic(api_key=api_key, max_retries=args.max_retries,
                                               timeout=120.0)
        self.usage = {"input_tokens": 0, "output_tokens": 0, "cache_creation_input_tokens": 0,
                      "cache_read_input_tokens": 0, "requests": 0}
        self.n_judged = 0  # responses successfully judged through the API in this run

    def request_kwargs(self, gen: dict) -> dict:
        a = self.args
        kw = dict(
            model=a.judge_model,
            max_tokens=a.max_tokens,
            # The rubric is identical for every call: cache it (5-minute TTL).
            system=[{"type": "text", "text": JUDGE_RUBRIC, "cache_control": {"type": "ephemeral"}}],
            messages=[{"role": "user", "content": build_user_message(gen)}],
            thinking={"type": "between_tools"} if a.thinking == "off" else {"type": "adaptive"},
            output_config={"effort": a.effort,
                           "format": {"type": "json_schema", "schema": OUTPUT_SCHEMA}},
        )
        if a.fallback == "default":
            kw.update(betas=["server-side-fallback-2026-07-01"], fallbacks="default")
        return kw

    async def judge_one(self, gen: dict) -> dict:
        last_err = None
        for _ in range(1 + self.args.parse_retries):
            kw = self.request_kwargs(gen)
            if "betas" in kw:
                resp = await self.client.beta.messages.create(**kw)
            else:
                resp = await self.client.messages.create(**kw)
            self.add_usage(resp.usage)
            if resp.stop_reason == "refusal":
                last_err = JudgeError(f"refusal: {getattr(resp, 'stop_details', None)}")
                continue
            if resp.stop_reason == "max_tokens":
                last_err = JudgeError("judge hit max_tokens")
                continue
            text = "".join(b.text for b in resp.content if b.type == "text")
            try:
                result = validate_judgement(json.loads(text))
            except (json.JSONDecodeError, JudgeError) as e:
                last_err = JudgeError(f"unusable judge output ({e}): {text[:200]!r}")
                continue
            self.n_judged += 1
            result["judge_model_served"] = resp.model
            result["judge_usage"] = {k: getattr(resp.usage, k, None) or 0 for k in
                                     ("input_tokens", "output_tokens",
                                      "cache_creation_input_tokens", "cache_read_input_tokens")}
            return result
        raise last_err

    def add_usage(self, u) -> None:
        self.usage["requests"] += 1
        for k in ("input_tokens", "output_tokens", "cache_creation_input_tokens",
                  "cache_read_input_tokens"):
            self.usage[k] += getattr(u, k, None) or 0


def rule_empty() -> dict:
    return {"rationale": "Empty response.", "correctness": 1, "fluency": 1,
            "instruction_following": 1, "correct_language": False, "overall": 1,
            "judge_model_served": "rule:empty", "judge_usage": None}


def cost_usd(usage: dict, model: str) -> float | None:
    if model not in PRICES:
        return None
    p_in, p_out, p_cw, p_cr = PRICES[model]
    return (usage["input_tokens"] * p_in + usage["output_tokens"] * p_out
            + usage["cache_creation_input_tokens"] * p_cw
            + usage["cache_read_input_tokens"] * p_cr) / 1e6


async def run(args: argparse.Namespace) -> None:
    gen_path = Path(args.generations or f"results/generations/{args.tag}.jsonl")
    out_path = Path(args.out or f"results/judge/{args.tag}.jsonl")
    if not gen_path.is_file():
        raise SystemExit(f"generations file not found: {gen_path}")
    gens = load_jsonl(gen_path)
    for g in gens:
        missing = [k for k in ("id", "task", "lang_in", "expected_lang", "prompt", "reference",
                               "response") if not isinstance(g.get(k), str)]
        if missing:
            raise SystemExit(f"{gen_path}: item {g.get('id')!r} lacks fields {missing}")

    done = {}
    if out_path.is_file():
        for r in load_jsonl(out_path):
            done[r["id"]] = r
    todo = [g for g in gens if g["id"] not in done]
    if args.limit is not None:
        todo = todo[:args.limit]
    print(f"[{args.tag}] {len(gens)} generations, {len(done)} already judged, judging {len(todo)} "
          f"with {args.judge_model} (thinking={args.thinking}, effort={args.effort})", flush=True)

    judge = Judge(args, load_api_key(args.api_key_file))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sem = asyncio.Semaphore(args.concurrency)
    failures: list[tuple[str, str]] = []
    t0 = time.time()

    async def work(g: dict, fh) -> None:
        async with sem:
            try:
                res = rule_empty() if not g["response"].strip() else await judge.judge_one(g)
            except (JudgeError, anthropic.APIError) as e:
                failures.append((g["id"], f"{type(e).__name__}: {e}"))
                print(f"  FAILED {g['id']}: {type(e).__name__}: {str(e)[:200]}", flush=True)
                return
        rec = {**g, **res, "judge_model": args.judge_model,
               "judge_settings": {"thinking": args.thinking, "effort": args.effort,
                                  "fallback": args.fallback},
               "rubric_sha256": RUBRIC_SHA256}
        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        fh.flush()  # appended as we go, so an interrupted run loses nothing
        done[g["id"]] = rec
        print(f"  {g['id']}: overall={res['overall']} corr={res['correctness']} "
              f"flu={res['fluency']} if={res['instruction_following']} "
              f"lang={res['correct_language']}", flush=True)

    with out_path.open("a", encoding="utf-8") as fh:
        # Send the first API request alone so the rubric is written to the prompt cache
        # before the concurrent requests start (otherwise they would all miss the cache).
        first = next((i for i, g in enumerate(todo) if g["response"].strip()), None)
        if first is not None:
            await work(todo[first], fh)
        await asyncio.gather(*(work(g, fh) for i, g in enumerate(todo) if i != first))
    await judge.client.close()

    # Rewrite the output in generation order (appends arrive in completion order).
    order = {g["id"]: i for i, g in enumerate(gens)}
    rows = sorted(done.values(), key=lambda r: order.get(r["id"], len(order)))
    tmp = out_path.with_suffix(".jsonl.tmp")
    tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    tmp.replace(out_path)

    elapsed = time.time() - t0
    cost = cost_usd(judge.usage, args.judge_model)
    n_api = judge.n_judged
    summary = {"tag": args.tag, "judge_model": args.judge_model, "this_run": {
        **judge.usage, "judged_via_api": n_api, "failures": failures,
        "elapsed_s": round(elapsed, 1),
        "estimated_cost_usd": round(cost, 5) if cost is not None else None,
        "estimated_cost_per_response_usd": round(cost / n_api, 5) if cost and n_api else None}}
    usage_path = Path(str(out_path) + ".usage.json")
    history = json.loads(usage_path.read_text()) if usage_path.is_file() else []
    history.append(summary)
    usage_path.write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")

    print(f"[{args.tag}] judged {len(todo) - len(failures)}/{len(todo)} in {elapsed:.1f}s; "
          f"{len(rows)}/{len(gens)} now in {out_path}")
    print(f"  tokens: input={judge.usage['input_tokens']} output={judge.usage['output_tokens']} "
          f"cache_write={judge.usage['cache_creation_input_tokens']} "
          f"cache_read={judge.usage['cache_read_input_tokens']} requests={judge.usage['requests']}")
    if cost is not None:
        per = f", ${cost / n_api:.5f} per judged response" if n_api else ""
        print(f"  estimated cost: ${cost:.4f}{per}")
    if failures:
        print(f"  {len(failures)} failures; rerun the same command to retry them", file=sys.stderr)
        sys.exit(1)


def main() -> None:
    asyncio.run(run(parse_args()))


if __name__ == "__main__":
    main()
