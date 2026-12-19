# Bilingual (Urdu–English) compact language model

CS 417 semester project: adapt `Qwen/Qwen2.5-0.5B` into a bilingual Urdu–English
instruction-following assistant with continual pre-training (CPT) followed by
supervised fine-tuning (SFT).

## Pipeline

1. `data/` preparation: Urdu corpus from Assignment 1 plus an English replay buffer; bilingual instruction dataset.
2. CPT: next-token prediction on the mixed corpus, at several Urdu:English ratios.
3. SFT: ChatML instruction tuning on the CPT checkpoint, and on the base model as a control.
4. Evaluation: Urdu and English perplexity, LLM-as-a-judge on 50+ bilingual prompts.

Setup and run commands will be added as each stage lands.
