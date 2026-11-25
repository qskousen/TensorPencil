#!/usr/bin/env python3
"""Prompt-token fixture for Nemotron-Labs-Image: the ids the model card's infer.py
feeds the model, from the checkpoint's own tokenizer and chat template
(apply_chat_template, add_generation_prompt, enable_thinking=False).

    /dump/venv-eg2/bin/python -P tools/gen_nemotron_image_prompt.py [checkpoint dir]

The default checkpoint dir is /mnt/watch/nemotron-labs-image. Writes
src/models/assets/nemotron_image_prompt.json, which a gated test compares against
the GGUF's tokenizer and template rendered by our Jinja engine.
"""
import hashlib
import json
import os
import sys

from transformers import AutoTokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "src", "models", "assets", "nemotron_image_prompt.json")

# The model card's system prompt and user-turn format, verbatim.
SYSTEM = (
    "Generate an image matching the requested resolution by detailing the color, "
    "quantity, text, shape, size, texture, spatial relationships of the objects "
    "and background."
)

CASES = [
    (1024, 1024, "A red fox sitting in fresh snow at dawn, soft golden light."),
    (1184, 880, "NEON sign reading 'OPEN 24/7' above a rain-soaked Tokyo alley, 3 cats, café, 東京の夜."),
    (880, 1184, "  Two  spaces,\ttabs\nand newlines;   McDonald's iPhone XML-HTTPRequest 1234567"),
    # Combining marks: tekken's letter runs take \p{M}, llama3's \p{L}+ does not.
    (1248, 832, "A poster that says नमस्ते दुनिया and สวัสดีครับ in gold letters."),
]

# llama.cpp tokenizes this tokenizer's "pixtral" tag with llama3's split.
LLAMA3_SPLIT = (
    "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*"
    "|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"
)


def llama3_split_ids(ckpt, text):
    from tokenizers import Tokenizer

    with open(os.path.join(ckpt, "tokenizer.json")) as f:
        tj = json.load(f)
    tj["pre_tokenizer"]["pretokenizers"][0]["pattern"]["Regex"] = LLAMA3_SPLIT
    return Tokenizer.from_str(json.dumps(tj)).encode(text, add_special_tokens=False).ids


def main():
    ckpt = sys.argv[1] if len(sys.argv) > 1 else "/mnt/watch/nemotron-labs-image"
    tok = AutoTokenizer.from_pretrained(ckpt, trust_remote_code=True)
    cases = []
    for w, h, prompt in CASES:
        messages = [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": f"Generate a {w}x{h} image.\n\n{prompt}"},
        ]
        ids = tok.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True, enable_thinking=False, return_tensors=None
        )
        if isinstance(ids, dict):
            ids = ids["input_ids"]
        text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        cases.append({"width": w, "height": h, "prompt": prompt, "text": text, "ids": list(map(int, ids))})

    # The corpus must tell the model's own split from llama.cpp's.
    assert any(llama3_split_ids(ckpt, c["prompt"]) != tok.encode(c["prompt"], add_special_tokens=False) for c in cases)

    framing = {name: tok.convert_tokens_to_ids(name) for name in ("<|img_start|>", "<|img_end|>", "<|vis_row|>")}
    vision = tok.unitron_token_ranges["vision"]
    with open(os.path.join(ckpt, "tokenizer.json"), "rb") as f:
        tj_sha = hashlib.sha256(f.read()).hexdigest()
    with open(os.path.join(ckpt, "chat_template.jinja"), "rb") as f:
        ct_sha = hashlib.sha256(f.read()).hexdigest()
    with open(OUT, "w") as f:
        json.dump(
            {
                "tokenizer_json_sha256": tj_sha,
                "chat_template_sha256": ct_sha,
                "system": SYSTEM,
                "framing": framing,
                "vision_start": int(vision["start_id"]),
                "vision_end": int(vision["end_id"]),
                "cases": cases,
            },
            f,
            ensure_ascii=False,
            indent=1,
        )
    print("wrote", OUT, [len(c["ids"]) for c in cases], framing)


if __name__ == "__main__":
    main()
