---
title: Urdu-English Qwen2.5-0.5B Chat
colorFrom: green
colorTo: indigo
sdk: gradio
sdk_version: 6.34.0
python_version: "3.12"
app_file: app.py
pinned: false
short_description: Bilingual Urdu-English chat with a fine-tuned Qwen2.5-0.5B
models:
  - bilalrana351/qwen2.5-0.5b-urdu-english
---

# Bilingual Urdu–English assistant

Demo of a course project for CS 417 (Large Language Models) at NUST SEECS: `Qwen/Qwen2.5-0.5B`
adapted to Urdu with continual pre-training on Urdu text (mixed with English replay), then
instruction-tuned on bilingual ChatML data. Ask questions, request summaries or translate
between Urdu and English.

This is a small research model (0.5B parameters). It makes mistakes, including factual errors
and imperfect translations, so do not rely on its answers. It runs on a shared free GPU (ZeroGPU), so the first reply can take a few
seconds to start. Settings such as temperature, the reply length and an optional system prompt
are under "Advanced settings".

- Model: [bilalrana351/qwen2.5-0.5b-urdu-english](https://huggingface.co/bilalrana351/qwen2.5-0.5b-urdu-english)
- Code: [github.com/bilalrana351/urdu-english-qwen](https://github.com/bilalrana351/urdu-english-qwen)

The follow-up model with better translation is [bilalrana351/qwen2.5-0.5b-urdu-english-enhanced](https://huggingface.co/bilalrana351/qwen2.5-0.5b-urdu-english-enhanced).
