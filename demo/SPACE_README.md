---
title: Urdu-English Qwen2.5-0.5B Chat
colorFrom: green
colorTo: indigo
sdk: gradio
sdk_version: 6.34.0
python_version: "3.12"
app_file: app.py
pinned: false
license: apache-2.0
short_description: Bilingual Urdu-English chat with a fine-tuned Qwen2.5-0.5B
models:
  - bilalrana351/qwen2.5-0.5b-urdu-english
---

# Bilingual Urdu–English assistant

Live demo of our CS 417 course project: `Qwen/Qwen2.5-0.5B` adapted to Urdu with continual
pre-training on Urdu text (mixed with English replay), then instruction-tuned on bilingual
ChatML data. Ask questions, request summaries or translate between Urdu and English.

The model has only 0.5B parameters and runs on CPU here, so replies take a few seconds and
can contain mistakes. Settings such as temperature and an optional system prompt are under
"Advanced settings".

Model: [bilalrana351/qwen2.5-0.5b-urdu-english](https://huggingface.co/bilalrana351/qwen2.5-0.5b-urdu-english).
To use another model, set the Space variable `MODEL_ID`.
