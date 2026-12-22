"""ChatML helpers shared by SFT training, evaluation and the demo.

Format (no default system prompt; an optional system turn may come first)::

    <|im_start|>user\n{content}<|im_end|>\n<|im_start|>assistant\n{content}<|im_end|>\n

`<|im_start|>` and `<|im_end|>` are already single special tokens in the Qwen2.5
tokenizer, so no vocabulary change is needed.

`CHATML_TEMPLATE` is set as `tokenizer.chat_template` on every SFT checkpoint, so
`tokenizer.apply_chat_template(messages, add_generation_prompt=True)` and
`build_prompt(messages)` produce exactly the same string.
"""

from __future__ import annotations

IM_START = "<|im_start|>"
IM_END = "<|im_end|>"
ROLES = ("system", "user", "assistant")

# Jinja template equivalent to `build_prompt` below.
CHATML_TEMPLATE = (
    "{%- for message in messages %}"
    "{{- '<|im_start|>' + message['role'] + '\\n' + message['content'] + '<|im_end|>' + '\\n' }}"
    "{%- endfor %}"
    "{%- if add_generation_prompt %}"
    "{{- '<|im_start|>assistant\\n' }}"
    "{%- endif %}"
)


def validate_messages(messages: list[dict]) -> None:
    """Raise ValueError unless `messages` is a well-formed conversation.

    Allowed: an optional leading system turn, then turns with role user/assistant.
    """
    if not isinstance(messages, list) or not messages:
        raise ValueError("messages must be a non-empty list")
    for i, m in enumerate(messages):
        if not isinstance(m, dict) or set(m) - {"role", "content"} or "role" not in m or "content" not in m:
            raise ValueError(f"message {i} must be a dict with exactly 'role' and 'content': {m!r}")
        if m["role"] not in ROLES:
            raise ValueError(f"message {i} has unknown role {m['role']!r}")
        if m["role"] == "system" and i != 0:
            raise ValueError("a system turn is only allowed as the first message")
        if not isinstance(m["content"], str):
            raise ValueError(f"message {i} content must be a string")


def render_turn(role: str, content: str) -> str:
    """One ChatML turn, including the trailing newline."""
    return f"{IM_START}{role}\n{content}{IM_END}\n"


def build_prompt(messages: list[dict], add_generation_prompt: bool = True) -> str:
    """Render `messages` as ChatML text (identical to applying CHATML_TEMPLATE).

    With `add_generation_prompt=True` the string ends with `<|im_start|>assistant\\n`,
    ready for the model to write the assistant reply.
    """
    validate_messages(messages)
    text = "".join(render_turn(m["role"], m["content"]) for m in messages)
    if add_generation_prompt:
        text += f"{IM_START}assistant\n"
    return text


def render_with_assistant_spans(messages: list[dict]) -> tuple[str, list[tuple[int, int]]]:
    """Render a full conversation and return the character spans to train on.

    Each span covers one assistant reply's content plus its closing `<|im_end|>`
    (not the `<|im_start|>assistant\\n` header and not the newline after `<|im_end|>`).
    Used by SFT to build the loss mask from the tokenizer's offset mapping.
    """
    validate_messages(messages)
    text, spans = "", []
    for m in messages:
        header = f"{IM_START}{m['role']}\n"
        start = len(text) + len(header)
        text += render_turn(m["role"], m["content"])
        if m["role"] == "assistant":
            # <|im_end|> is part of the span so the model also learns when to stop.
            spans.append((start, start + len(m["content"]) + len(IM_END)))
    return text, spans
