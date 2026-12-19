from __future__ import annotations


def apply_generation_chat_template(tokenizer, messages: list[dict[str, str]]) -> str:
    if getattr(tokenizer,'_vaer_native_template',False):
        from common.backbones import generation_prompt
        return generation_prompt(tokenizer,messages)
    try:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    except TypeError:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
