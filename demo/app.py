"""Gradio chat demo for the bilingual Urdu-English Qwen2.5-0.5B assistant.

Multi-turn chat with streamed replies. Each user message goes through
`urdullm.normalize.normalize_text` (the same normalisation as the training data), the
conversation is rendered with the tokenizer's own chat template (our SFT model ships the
ChatML template from `urdullm/chat.py`, with no default system prompt), and generation stops
at `<|im_end|>` or `<|endoftext|>`. Oldest turns are dropped when the conversation no
longer fits the context budget. Urdu messages are shown right-to-left in a Nastaliq font;
direction is decided per paragraph, so English and mixed conversations still read normally.

Runs on GPU (bf16, or fp16 if bf16 is unsupported) or CPU (fp32), detected automatically.

Run from the repo root (or from a Hugging Face Space, where `urdullm/` sits next to this file):

    python demo/app.py                                   # default model, see MODEL_ID below
    MODEL_ID=Qwen/Qwen2.5-0.5B-Instruct python demo/app.py
    python demo/app.py --model /workspace/checkpoints/sft_cpt_u80/final --port 7860
    CUDA_VISIBLE_DEVICES="" python demo/app.py           # force CPU
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import threading
import time
from pathlib import Path

# `urdullm` lives at the repo root (python demo/app.py) or next to this file (Space layout).
_HERE = Path(__file__).resolve().parent
for _candidate in (_HERE, _HERE.parent):
    if (_candidate / "urdullm" / "__init__.py").is_file():
        sys.path.insert(0, str(_candidate))
        break
else:
    raise SystemExit(f"cannot find the urdullm package next to {_HERE} or in {_HERE.parent}")

import gradio as gr  # noqa: E402
import torch  # noqa: E402
from transformers import (  # noqa: E402
    AutoModelForCausalLM,
    AutoTokenizer,
    GenerationConfig,
    StoppingCriteria,
    StoppingCriteriaList,
    TextIteratorStreamer,
)

from urdullm.chat import CHATML_TEMPLATE  # noqa: E402
from urdullm.normalize import normalize_text  # noqa: E402

DEFAULT_MODEL_ID = "bilalrana351/qwen2.5-0.5b-urdu-english"
STOP_TOKENS = ("<|im_end|>", "<|endoftext|>")

# Decoding defaults: close to the evaluation setting (greedy, repetition penalty 1.1, 320 tokens),
# with a little temperature so regenerating can give a different answer. Temperature 0 = greedy.
DEFAULT_TEMPERATURE = 0.2
DEFAULT_TOP_P = 0.9
DEFAULT_MAX_NEW_TOKENS = 320
DEFAULT_REPETITION_PENALTY = 1.1

TITLE = "Bilingual Urdu–English assistant"
SUBTITLE = "Qwen2.5-0.5B with continual pre-training and instruction tuning"
DISCLAIMER = ("This is a small research model (0.5B parameters) and it can make mistakes, "
              "so please double-check anything important.")

# (message, label shown on the example button). QA, summarisation and translation in both
# languages. Labels keep the long summarisation passages from filling the screen.
EXAMPLES = [
    ("What causes the seasons on Earth? Answer in two or three sentences.",
     "Question (English): What causes the seasons on Earth?"),
    ("پاکستان کا سب سے اونچا پہاڑ کون سا ہے اور یہ کس پہاڑی سلسلے میں واقع ہے؟",
     "سوال (اردو): پاکستان کا سب سے اونچا پہاڑ کون سا ہے؟"),
    ("کمپیوٹر میں RAM اور ہارڈ ڈسک میں کیا فرق ہے؟ آسان الفاظ میں سمجھائیں۔",
     "سوال (اردو): RAM اور ہارڈ ڈسک میں کیا فرق ہے؟"),
    ("Summarize the following paragraph in one sentence:\n\n"
     "Solar panels convert sunlight directly into electricity using semiconductor cells. "
     "Their price has fallen sharply over the past decade, which has made rooftop solar "
     "affordable for many households and small businesses. In countries with frequent power "
     "cuts, solar systems paired with batteries also provide a more reliable supply of electricity.",
     "Summarize (English): a paragraph about solar panels"),
    ("مندرجہ ذیل متن کا دو جملوں میں خلاصہ لکھیں:\n\n"
     "لاہور پاکستان کا دوسرا بڑا شہر اور صوبہ پنجاب کا دارالحکومت ہے۔ یہ شہر اپنی تاریخی "
     "عمارتوں، جیسے بادشاہی مسجد، شاہی قلعہ اور شالامار باغ کی وجہ سے مشہور ہے۔ لاہور کو "
     "پاکستان کا ثقافتی مرکز بھی کہا جاتا ہے کیونکہ یہاں ادب، موسیقی اور کھانوں کی ایک پرانی "
     "روایت موجود ہے۔ ہر سال ہزاروں سیاح ان مقامات کو دیکھنے کے لیے یہاں آتے ہیں۔",
     "خلاصہ (اردو): لاہور کے بارے میں ایک پیراگراف"),
    ("Translate into Urdu: The library will remain closed on Sunday because of the public holiday.",
     "Translate English → Urdu: The library will remain closed on Sunday…"),
    ("اس جملے کا انگریزی میں ترجمہ کریں: بارش کی وجہ سے آج کا کرکٹ میچ ملتوی کر دیا گیا ہے۔",
     "ترجمہ (اردو سے انگریزی): بارش کی وجہ سے آج کا کرکٹ میچ…"),
]

# Fonts for Urdu text. Noto Nastaliq Urdu is loaded from Google Fonts (see HEAD); the rest
# are fallbacks that are often installed locally (Windows ships "Urdu Typesetting").
URDU_FONTS = ('"Noto Nastaliq Urdu", "Jameel Noori Nastaleeq", "Urdu Typesetting", '
              '"Noto Naskh Arabic", "Noto Sans Arabic", "Segoe UI", serif')

HEAD = """
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link rel="stylesheet"
      href="https://fonts.googleapis.com/css2?family=Noto+Nastaliq+Urdu:wght@400..700&family=Noto+Naskh+Arabic:wght@400..700&display=swap">
"""

# Direction handling. Gradio renders every chat message with a fixed dir="ltr" (or "rtl" for
# the whole chatbot), which is wrong for a bilingual chat, so the JS below sets `dir` on each
# message, each paragraph/list item inside it, the example buttons and the text boxes, from
# the first strongly-directional character (the same rule as the HTML dir="auto" algorithm).
# The CSS then styles [dir="rtl"] with the Urdu font. `unicode-bidi: plaintext` is a CSS-only
# fallback that gives each paragraph its own direction even if the script does not run.
CSS = f"""
#chat .message-content p, #chat .message-content li, #chat .message-content blockquote,
#chat .message-content h1, #chat .message-content h2, #chat .message-content h3,
#chat .message-content h4, #chat .message-content td, #chat .message-content th,
textarea {{
  unicode-bidi: plaintext;
  text-align: start;
}}
#chat [dir="rtl"], textarea[dir="rtl"] {{
  font-family: {URDU_FONTS};
  line-height: 2.2;   /* Nastaliq has tall ascenders and deep descenders */
}}
#chat [data-testid][dir="rtl"] {{ font-size: 1.05em; }}  /* message level only, so it does not compound */
#chat [dir="rtl"] ul, #chat [dir="rtl"] ol {{ padding-right: 1.5em; padding-left: 0; }}
/* Code stays left-to-right even inside an Urdu message. */
#chat pre, #chat pre * {{ direction: ltr; text-align: left; unicode-bidi: isolate; }}
#chat code {{ unicode-bidi: isolate; }}
.disclaimer {{ opacity: 0.8; font-size: 0.95em; }}
"""

JS = r"""
() => {
  const RTL = /[֐-ࣿיִ-﷿ﹰ-﻿]/;
  // Strong characters: Latin, Greek, Cyrillic letters (LTR) and Hebrew/Arabic-script letters (RTL).
  const STRONG = /[A-Za-zÀ-ʯͰ-ϿЀ-ӿ֐-ࣿיִ-﷿ﹰ-﻿]/;
  const dirOf = (text) => {
    const m = (text || "").match(STRONG);
    return m ? (RTL.test(m[0]) ? "rtl" : "ltr") : null;
  };
  const setDir = (el, d) => { if (d && el.getAttribute("dir") !== d) el.setAttribute("dir", d); };
  const BLOCKS = "p, li, h1, h2, h3, h4, h5, h6, blockquote, td, th";

  const apply = () => {
    const chat = document.getElementById("chat");
    if (chat) {
      chat.querySelectorAll('[data-testid="user"], [data-testid="bot"]').forEach((msg) => {
        const d = dirOf(msg.textContent);
        setDir(msg, d);
        msg.querySelectorAll(BLOCKS).forEach((el) => {
          if (!el.closest("pre")) setDir(el, dirOf(el.textContent) || d);
        });
      });
      chat.querySelectorAll('[class*="example-text"]').forEach((el) => setDir(el, dirOf(el.textContent)));
    }
    document.querySelectorAll("textarea").forEach((ta) => setDir(ta, dirOf(ta.value) || "auto"));
  };

  let scheduled = false;
  const schedule = () => {
    if (scheduled) return;
    scheduled = true;
    requestAnimationFrame(() => { scheduled = false; apply(); });
  };
  new MutationObserver(schedule).observe(document.body, { childList: true, subtree: true, characterData: true });
  // Typing (and example clicks, which set the value programmatically) do not always mutate the DOM.
  document.addEventListener("input", schedule, true);
  setInterval(apply, 1000);
  apply();
}
"""

log = logging.getLogger("demo")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--model", default=os.environ.get("MODEL_ID", DEFAULT_MODEL_ID),
                   help="Hub id or local directory (env MODEL_ID)")
    p.add_argument("--template", choices=["model", "chatml"],
                   default=os.environ.get("CHAT_TEMPLATE", "model"),
                   help="model = the tokenizer's own chat template; chatml = force urdullm.chat."
                        "CHATML_TEMPLATE (e.g. for a checkpoint saved without one) (env CHAT_TEMPLATE)")
    p.add_argument("--max-context-tokens", type=int,
                   default=int(os.environ.get("MAX_CONTEXT_TOKENS", 2048)),
                   help="prompt + reply budget; older turns are dropped beyond it. SFT used 1024-token "
                        "examples, so very long contexts are out of distribution anyway (env MAX_CONTEXT_TOKENS)")
    p.add_argument("--device", default=None, help="cuda / cpu (default: cuda if available)")
    p.add_argument("--host", default=None, help="server name (default: Gradio's, or GRADIO_SERVER_NAME)")
    p.add_argument("--port", type=int, default=None, help="server port (default: Gradio's, or GRADIO_SERVER_PORT)")
    p.add_argument("--share", action="store_true", help="create a public gradio.live link")
    return p.parse_args()


class StopOnEvent(StoppingCriteria):
    """Stops generation when the user presses Stop (the streaming generator is closed)."""

    def __init__(self, event: threading.Event):
        self.event = event

    def __call__(self, input_ids, scores, **kwargs) -> torch.BoolTensor:
        # One flag per sequence in the batch, as transformers expects.
        return torch.full((input_ids.shape[0],), self.event.is_set(), dtype=torch.bool,
                          device=input_ids.device)


def message_text(content) -> str:
    """Plain text of a Gradio history message (a string or a list of content blocks)."""
    if isinstance(content, str):
        return content
    if isinstance(content, dict):
        return content.get("text", "") if content.get("type", "text") == "text" else ""
    if isinstance(content, (list, tuple)):
        return "".join(message_text(c) for c in content)
    return ""  # files / components: this is a text-only model


class ChatModel:
    def __init__(self, model_id: str, template: str, max_context_tokens: int, device: str | None):
        self.model_id = model_id
        self.max_context_tokens = max_context_tokens
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        if self.device.startswith("cuda"):
            self.dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        else:
            self.dtype = torch.float32  # half precision is slow (or unsupported) on most CPUs

        log.info("loading %s on %s (%s)", model_id, self.device, self.dtype)
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        if template == "chatml":
            self.tokenizer.chat_template = CHATML_TEMPLATE
        if not self.tokenizer.chat_template:
            raise SystemExit(f"{model_id} has no chat template; pass --template chatml to use ours")
        self.stop_ids = self.tokenizer.convert_tokens_to_ids(list(STOP_TOKENS))
        if any(i is None or i == self.tokenizer.unk_token_id for i in self.stop_ids):
            raise SystemExit(f"tokenizer lacks one of the stop tokens {STOP_TOKENS}: {self.stop_ids}")

        self.model = AutoModelForCausalLM.from_pretrained(model_id, dtype=self.dtype)
        self.model.to(self.device).eval()
        # Replace the checkpoint's generation defaults (e.g. the Instruct model's temperature 0.7,
        # top_k 20), which would otherwise be merged into every call; see stream_reply.
        self.model.generation_config = GenerationConfig(eos_token_id=self.stop_ids,
                                                        pad_token_id=self.stop_ids[1])
        self.lock = threading.Lock()  # one generation at a time (one model, small machine)

    def build_input_ids(self, messages: list[dict], max_new_tokens: int) -> tuple[list[int], int]:
        """Token ids of the chat prompt, dropping the oldest turns until it fits the budget.

        `messages` is [optional system] + alternating user/assistant turns ending with a user turn.
        Returns (ids, number of earlier user turns dropped).
        """
        budget = self.max_context_tokens - max_new_tokens
        # The system prompt is always kept; only old conversation turns get trimmed.
        system = messages[:1] if messages[0]["role"] == "system" else []
        turns = messages[len(system):]
        dropped = 0
        while True:
            text = self.tokenizer.apply_chat_template(system + turns, tokenize=False,
                                                      add_generation_prompt=True)
            ids = self.tokenizer(text, add_special_tokens=False)["input_ids"]
            if len(ids) <= budget:
                return ids, dropped
            if len(turns) <= 1:
                raise gr.Error(f"The message is too long ({len(ids)} prompt tokens; the budget is "
                               f"{budget} with {max_new_tokens} new tokens). Please shorten it.")
            # Drop the oldest user turn and the assistant reply that followed it.
            turns = turns[2:] if len(turns) > 2 and turns[1]["role"] == "assistant" else turns[1:]
            dropped += 1

    def stream_reply(self, message: str, history: list[dict], system_prompt: str, temperature: float,
                     top_p: float, max_new_tokens: int, repetition_penalty: float):
        """Gradio ChatInterface callback: yields the growing assistant reply."""
        user_text = normalize_text(message_text(message))
        if not user_text:
            raise gr.Error("Please type a message.")
        messages = []
        if system_prompt and normalize_text(system_prompt):
            messages.append({"role": "system", "content": normalize_text(system_prompt)})
        for turn in history:
            if turn.get("role") not in ("user", "assistant"):
                continue
            text = message_text(turn.get("content"))
            text = normalize_text(text) if turn["role"] == "user" else text.strip()
            if not text:
                continue
            if messages and messages[-1]["role"] == turn["role"]:  # merge consecutive same-role turns
                messages[-1]["content"] += "\n\n" + text
            else:
                messages.append({"role": turn["role"], "content": text})
        if messages and messages[-1]["role"] == "user":  # e.g. an earlier reply was stopped empty
            messages[-1]["content"] += "\n\n" + user_text
        else:
            messages.append({"role": "user", "content": user_text})

        max_new_tokens = int(max_new_tokens)
        input_ids, dropped = self.build_input_ids(messages, max_new_tokens)
        if dropped:
            gr.Warning(f"The conversation was too long, so the {dropped} oldest turn(s) were left out.")

        sampling = temperature > 0
        # Every decoding parameter is set explicitly (the model's own defaults were cleared at load).
        gen_config = GenerationConfig(
            max_new_tokens=max_new_tokens,
            do_sample=sampling,
            temperature=float(temperature) if sampling else None,
            top_p=float(top_p) if sampling else None,
            top_k=None,
            repetition_penalty=float(repetition_penalty),
            eos_token_id=self.stop_ids,
            pad_token_id=self.stop_ids[1],
        )
        stop_event = threading.Event()
        streamer = TextIteratorStreamer(self.tokenizer, skip_prompt=True, skip_special_tokens=True,
                                        timeout=600)
        result: dict = {}

        def generate():
            try:
                with torch.inference_mode():
                    out = self.model.generate(
                        input_ids=torch.tensor([input_ids], device=self.device),
                        attention_mask=torch.ones(1, len(input_ids), dtype=torch.long, device=self.device),
                        generation_config=gen_config,
                        stopping_criteria=StoppingCriteriaList([StopOnEvent(stop_event)]),
                        streamer=streamer,
                    )
                result["n_new"] = out.shape[1] - len(input_ids)
            except Exception as e:  # surfaced to the user below instead of hanging the stream
                result["error"] = e
                streamer.end()

        with self.lock:
            t0 = time.time()
            thread = threading.Thread(target=generate, daemon=True)
            thread.start()
            reply = ""
            finished = False
            try:
                for chunk in streamer:
                    reply += chunk
                    yield reply.strip()
                finished = True
            finally:
                # Runs on normal completion and when Gradio closes the generator (Stop button,
                # closed tab): in the latter case the event makes generate() stop at the next token.
                stop_event.set()
                thread.join()
                elapsed = time.time() - t0
                n_new = result.get("n_new", 0)
                log.info("reply %s: %d prompt tokens, %d new tokens in %.1fs (%.1f tok/s)%s",
                         "done" if finished else "stopped by user", len(input_ids), n_new, elapsed,
                         n_new / elapsed if elapsed else 0.0,
                         f", {dropped} old turns dropped" if dropped else "")
        if "error" in result:
            raise gr.Error(f"Generation failed: {result['error']}")
        if not reply.strip():
            yield "(empty reply)"


def build_ui(chat: ChatModel) -> gr.ChatInterface:
    device = "GPU" if chat.device.startswith("cuda") else "CPU"
    description = (
        f"<div style='text-align:center'><b>{SUBTITLE}</b><br>"
        f"Model: <code>{chat.model_id}</code> on {device}. Ask in Urdu or English.<br>"
        f"<span class='disclaimer'>{DISCLAIMER}</span></div>"
    )
    additional_inputs = [
        gr.Textbox(label="System prompt (optional)", lines=2, value="",
                   placeholder="Empty by default: the model was fine-tuned without a system prompt.",
                   render=False),
        gr.Slider(0.0, 1.5, value=DEFAULT_TEMPERATURE, step=0.05, label="Temperature (0 = greedy)",
                  render=False),
        gr.Slider(0.05, 1.0, value=DEFAULT_TOP_P, step=0.05, label="Top-p", render=False),
        gr.Slider(16, 1024, value=DEFAULT_MAX_NEW_TOKENS, step=16, label="Max new tokens", render=False),
        gr.Slider(1.0, 1.5, value=DEFAULT_REPETITION_PENALTY, step=0.01, label="Repetition penalty",
                  render=False),
    ]
    return gr.ChatInterface(
        fn=chat.stream_reply,
        chatbot=gr.Chatbot(elem_id="chat", height=520, layout="bubble", buttons=["copy"],
                           placeholder="Ask a question, or pick an example below. "
                                       "اردو یا انگریزی میں سوال پوچھیں۔"),
        textbox=gr.Textbox(placeholder="Type a message in Urdu or English… / اپنا پیغام لکھیں…",
                           submit_btn=True, stop_btn=True, autofocus=True, show_label=False,
                           lines=1, max_lines=8),
        additional_inputs=additional_inputs,
        additional_inputs_accordion=gr.Accordion("Advanced settings", open=False),
        # Only the message is given, so the examples show inside the chatbot and run on click
        # with whatever settings are currently selected.
        examples=[[text] for text, _ in EXAMPLES],
        example_labels=[label for _, label in EXAMPLES],
        cache_examples=False,  # Spaces default is True: would generate every example at startup
        title=TITLE,
        description=description,
        api_name="chat",
        fill_height=True,
    )


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    for name in ("httpx", "httpx2"):  # one INFO line per HTTP request otherwise
        logging.getLogger(name).setLevel(logging.WARNING)
    args = parse_args()
    chat = ChatModel(args.model, args.template, args.max_context_tokens, args.device)
    demo = build_ui(chat)
    demo.queue(default_concurrency_limit=1).launch(
        server_name=args.host, server_port=args.port, share=args.share,
        css=CSS, js=JS, head=HEAD, theme=gr.themes.Soft(),
    )


if __name__ == "__main__":
    main()
