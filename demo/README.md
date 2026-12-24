# Live demo (Gradio)

`demo/app.py` is a bilingual Urdu–English chat interface for the fine-tuned model:
multi-turn chat with streamed replies, example prompts (question answering, summarisation and
translation in both directions), and right-to-left rendering with a Nastaliq font for Urdu
messages.

How a message is processed:

1. The user message goes through `urdullm.normalize.normalize_text`, the same normalisation
   as the training data.
2. The conversation is rendered with the tokenizer's chat template. Our SFT model ships the
   ChatML template from `urdullm/chat.py`, which has no default system prompt. A system prompt
   can be added under "Advanced settings".
3. If the prompt plus `max_new_tokens` would exceed `--max-context-tokens` (default 2048), the
   oldest user/assistant turns are dropped and the user sees a warning.
4. Generation stops at `<|im_end|>` or `<|endoftext|>`. The defaults are temperature 0.2 (0
   means greedy, the setting used in our evaluation), top-p 0.9, repetition penalty 1.1 and
   320 new tokens.

The app uses the GPU if one is available (bf16, or fp16 on GPUs without bf16) and otherwise the
CPU (float32).

## Run locally

From the repo root:

```bash
pip install -r requirements.txt     # or: pip install -r demo/requirements.txt gradio==6.34.0 (CPU only)
python demo/app.py                  # http://127.0.0.1:7860
```

| option | env variable | default |
|---|---|---|
| `--model` | `MODEL_ID` | `bilalrana351/qwen2.5-0.5b-urdu-english` (Hub id or local directory) |
| `--template {model,chatml}` | `CHAT_TEMPLATE` | `model` (use the tokenizer's template); `chatml` forces ours |
| `--max-context-tokens` | `MAX_CONTEXT_TOKENS` | `2048` |
| `--device` | | `cuda` if available, else `cpu` |
| `--host`, `--port`, `--share` | `GRADIO_SERVER_NAME`, `GRADIO_SERVER_PORT` | Gradio defaults |

Examples:

```bash
python demo/app.py --model /workspace/checkpoints/sft_cpt_u70/final   # a local checkpoint
MODEL_ID=Qwen/Qwen2.5-0.5B-Instruct python demo/app.py                # official Instruct model, for comparison
CUDA_VISIBLE_DEVICES="" python demo/app.py                            # force CPU
python demo/app.py --host 0.0.0.0 --port 7860                         # reachable from other machines
```

**Follow-up (phase 2) model.** The enhanced model, which translates better (+2 to +3 chrF++ on
FLORES with greedy decoding, see `results/enhancements.md`) but is not better on facts or on the
60-prompt judge, runs the same way:

```bash
MODEL_ID=bilalrana351/qwen2.5-0.5b-urdu-english-enhanced python demo/app.py
```

The demo samples (temperature 0.2) and has no beam-search option, so it does not reproduce the
beam-search benchmark scores; set the temperature to 0 for greedy decoding.

On a remote GPU machine, forward the port with `ssh -L 7860:127.0.0.1:7860 <host>` and open
http://127.0.0.1:7860 locally.

Note: the official `Qwen/Qwen2.5-0.5B-Instruct` template adds Qwen's own default system prompt
when the system-prompt box is empty. Our model's template does not.

## Deploy as a Hugging Face Space

The demo is hosted at <https://huggingface.co/spaces/bilalrana351/urdu-english-qwen-demo> on ZeroGPU (a free shared GPU). Hugging Face no longer lets free
accounts create Gradio Spaces on CPU hardware, but ZeroGPU Spaces are allowed. The Space holds
the three files in `demo/space/` (`app.py`, `requirements.txt`, `README.md`), a copy of
`demo/app.py` named `demo_app.py`, and the `urdullm/` package. `demo/space/app.py` loads the
model once and wraps the reply function in `@spaces.GPU`, so each request borrows a GPU for a few
seconds. The CPU instructions below (`demo/SPACE_README.md`, `demo/requirements.txt`) are for an
account that can host CPU Spaces; they were prepared but not run end to end.
`app.py` finds `urdullm/` whether it sits next to `app.py` (Space) or
one level up (this repo).

From the repo root, with `huggingface_hub` 2.x (`hf` CLI) and a write token:

```bash
mkdir -p /tmp/space && cp demo/app.py demo/requirements.txt /tmp/space/
cp demo/SPACE_README.md /tmp/space/README.md
rsync -a --exclude __pycache__ urdullm /tmp/space/
hf repos create <user>/urdu-english-chat --repo-type space --space-sdk gradio --public
hf upload <user>/urdu-english-chat /tmp/space . --repo-type space
```

`demo/requirements.txt` installs the CPU-only build of torch. Gradio comes from `sdk_version`
in `SPACE_README.md`, so it is not listed there. To serve a different model, set the
Space variable `MODEL_ID` in the Space settings. The model repo must be public, or the Space
needs an `HF_TOKEN` secret that can read it.

## Tested

The app was tested with Gradio 6.34.0, transformers 5.27.1 and torch 2.14.1 on Python 3.12,
with `Qwen/Qwen2.5-0.5B-Instruct` standing in for our model, through `gradio_client` on GPU and
CPU only. The published model itself was checked separately by loading it from the Hub and
generating with its chat template. The page itself (right-to-left layout and the Urdu font) has not yet been checked by eye
in a browser.
