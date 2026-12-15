"""Encode every prompt once with Wan's umT5 text encoder, on the laptop CPU.

The text encoder is 22.7 GB on disk (about 12 GB RAM in bf16), larger than the rest of the model combined, so it
never goes to Kaggle. This script reproduces WanPipeline's own prompt encoding (same cleaning, same tokenizer
settings) and stores only the real tokens of each prompt. TextCache zero-pads them back to 512 on the GPU, exactly
as the pipeline does.

By default prompts are encoded without padding, which is much faster on CPU. With the attention mask, umT5 gives
the same outputs for the real tokens either way, up to floating-point rounding. Use --pad-to-max to reproduce
the pipeline bit for bit.

    python -m steer.text_cache --config configs/default.yaml

CogVideoX (`model.family: cogvideox`) uses T5-XXL and, unlike Wan, encodes each prompt padded to 226 tokens with no
attention mask, so the padding positions carry real features. Its cache stores all 226 positions per prompt (fp16).
That is about 15 times more tokens per prompt, too slow on CPU: run it on a GPU, in fp16 as its pipeline does.

    python -m steer.text_cache --config configs/cogx.yaml --device cuda --dtype float16
"""
from __future__ import annotations

import argparse
import html
import os
import re
import time

import torch

from .data import all_prompts, load_config, text_cache_path

MAX_LEN = 512


def prompt_clean(text: str) -> str:
    """Same cleaning as diffusers.pipelines.wan.pipeline_wan.prompt_clean."""
    try:
        import ftfy

        text = ftfy.fix_text(text)
    except ImportError:
        pass
    text = html.unescape(html.unescape(text)).strip()
    return re.sub(r"\s+", " ", text).strip()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--out", default=None, help="output file (default cache/text_embeds.pt)")
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float32", "float16"],
                    help="encoder precision; on CPU float32 needs about 23 GB RAM; float16 is for a GPU")
    ap.add_argument("--device", default="cpu", help="cpu, or cuda for the CogVideoX encoder")
    ap.add_argument("--threads", type=int, default=os.cpu_count())
    ap.add_argument("--pad-to-max", action="store_true", help="pad to 512 tokens like the pipeline (slower)")
    args = ap.parse_args()

    cfg = load_config(args.config)
    cogvideox = cfg["model"].get("family", "wan") == "cogvideox"
    max_len = 226 if cogvideox else MAX_LEN
    out = text_cache_path(args.out, cfg)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.threads)

    prompts = all_prompts(cfg)
    embeds: dict[str, torch.Tensor] = {}
    if out.exists():
        embeds = torch.load(out, map_location="cpu")["embeds"]
    todo = [p for p in prompts if p not in embeds]
    print(f"{len(prompts)} prompts, {len(todo)} to encode -> {out}")
    if not todo:
        return

    from transformers import AutoTokenizer, T5EncoderModel, UMT5EncoderModel

    model_id = cfg["model"]["id"]
    tokenizer = AutoTokenizer.from_pretrained(model_id, subfolder="tokenizer")
    encoder = (T5EncoderModel if cogvideox else UMT5EncoderModel).from_pretrained(
        model_id, subfolder="text_encoder", torch_dtype=getattr(torch, args.dtype), low_cpu_mem_usage=True
    ).eval().to(args.device)

    def save() -> None:
        meta = {"model": model_id, "max_len": max_len, "dtype": args.dtype, "padded": cogvideox or args.pad_to_max}
        torch.save({"embeds": embeds, "meta": meta}, out)

    start = time.time()
    for i, prompt in enumerate(todo, 1):
        if cogvideox:  # as CogVideoXPipeline._get_t5_prompt_embeds: padded to 226, no attention mask, no cleaning
            ids = tokenizer([prompt], padding="max_length", max_length=max_len, truncation=True,
                            add_special_tokens=True, return_tensors="pt").input_ids
            with torch.inference_mode():
                hidden = encoder(ids.to(args.device))[0]
            if not torch.isfinite(hidden).all():
                raise RuntimeError(f"non-finite text features for {prompt!r}; try --dtype float32")
            embeds[prompt] = hidden[0].to("cpu", torch.float16).contiguous()
        else:
            tokens = tokenizer(
                [prompt_clean(prompt)],
                padding="max_length" if args.pad_to_max else False,
                max_length=MAX_LEN,
                truncation=True,
                add_special_tokens=True,
                return_attention_mask=True,
                return_tensors="pt",
            )
            n = int(tokens.attention_mask.sum())
            with torch.inference_mode():
                hidden = encoder(tokens.input_ids, tokens.attention_mask).last_hidden_state
            embeds[prompt] = hidden[0, :n].float().contiguous()
        if i % 20 == 0 or i == len(todo):
            save()
            rate = (time.time() - start) / i
            print(f"  {i}/{len(todo)}  {rate:.1f} s/prompt  about {rate * (len(todo) - i) / 60:.0f} min left")
    print("done")


if __name__ == "__main__":
    main()
