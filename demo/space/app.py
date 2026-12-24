"""Hugging Face Space entry point (ZeroGPU). The demo itself is demo_app.py, a copy of
demo/app.py from the code repository; this file only loads the model once and wraps the
reply function so that each request borrows a GPU for a few seconds."""
import spaces  # must be imported before torch on ZeroGPU

import logging
import os

import gradio as gr
import torch

import demo_app as d

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
for name in ("httpx", "httpx2"):
    logging.getLogger(name).setLevel(logging.WARNING)

# No real GPU is attached while the Space starts, so skip the hardware probe: ZeroGPU cards support bf16.
torch.cuda.is_bf16_supported = lambda *a, **k: True

chat = d.ChatModel(os.environ.get("MODEL_ID", d.DEFAULT_MODEL_ID),
                   os.environ.get("CHAT_TEMPLATE", "model"),
                   int(os.environ.get("MAX_CONTEXT_TOKENS", 2048)), "cuda")


@spaces.GPU(duration=30)
def reply(message, history, system_prompt, temperature, top_p, max_new_tokens, repetition_penalty):
    yield from d.ChatModel.stream_reply(chat, message, history, system_prompt, temperature, top_p,
                                        max_new_tokens, repetition_penalty)


chat.stream_reply = reply
demo = d.build_ui(chat)
demo.queue(default_concurrency_limit=1).launch(css=d.CSS, js=d.JS, head=d.HEAD, theme=gr.themes.Soft())
