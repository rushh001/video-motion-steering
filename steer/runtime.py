"""Shared start-up for the GPU scripts: arguments, pipeline, hooks, text cache."""
from __future__ import annotations

import argparse

from .data import text_cache_path
from .hooks import SteeringController
from .model import TextCache, load_pipeline


def add_common_args(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--config", required=True, help="e.g. configs/screening.yaml")
    ap.add_argument("--text-cache", default=None, help="text_embeds.pt (default cache/ or $VMS_TEXT_CACHE)")
    ap.add_argument("--device", default="cuda", help="cuda, cuda:0, cuda:1, ...")


def load_runtime(cfg: dict, args):
    """Returns (pipe, controller, text cache, negative-prompt embedding)."""
    pipe = load_pipeline(cfg, args.device)
    ctrl = SteeringController(pipe.transformer).attach()
    cache = TextCache(text_cache_path(args.text_cache, cfg), pipe._execution_device, pipe.transformer.dtype)
    neg = cache.get(cfg["negative_prompt"])
    return pipe, ctrl, cache, neg
