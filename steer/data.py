"""Configs, prompt files and output locations shared by every script."""
from __future__ import annotations

import copy
import json
import os
import random
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def save_atomic(obj, path: Path) -> None:
    """torch.save to a temporary file, then rename, so a run stopped mid-save never leaves a half-written file that
    a re-run would skip as done."""
    import torch

    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def _merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def load_config(path: str | Path) -> dict:
    """Load a YAML config. A `base:` key names another config (relative to this one) whose values it overrides."""
    path = Path(path)
    if not path.is_absolute() and not path.exists():
        path = PROJECT_ROOT / path
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    base = cfg.pop("base", None)
    if base:
        cfg = _merge(load_config(path.parent / base), cfg)
    return cfg


def project_file(rel: str | Path) -> Path:
    rel = Path(rel)
    return rel if rel.is_absolute() else PROJECT_ROOT / rel


def output_root() -> Path:
    """Where results go. Set VMS_OUTPUT to write somewhere else (e.g. /kaggle/working/vms_out)."""
    return Path(os.environ.get("VMS_OUTPUT", str(PROJECT_ROOT / "results")))


def text_cache_path(override: str | None = None, cfg: dict | None = None) -> Path:
    """`text_cache_file` in a config names a cache of its own under <output>/cache (another model's text encoder)."""
    if override:
        return Path(override)
    if cfg and cfg.get("text_cache_file"):
        return output_root() / "cache" / cfg["text_cache_file"]
    return Path(os.environ.get("VMS_TEXT_CACHE", str(PROJECT_ROOT / "cache" / "text_embeds.pt")))


class Paths:
    """Output locations for one config. Activations, vectors and ranges are per attribute (plus an optional `variant`,
    e.g. f33 for 33-frame recordings, so different generation settings never share files); sweeps per config name.
    `vector_name` gives a second vector from the same activations its own file (vectors_pan_reg.pt)."""

    def __init__(self, cfg: dict):
        root = output_root()
        attr = cfg["attribute"] + (f"_{cfg['variant']}" if cfg.get("variant") else "")
        self.activations = root / "activations" / attr
        self.calibration = root / "calibration" / attr
        self.vectors = root / f"vectors_{cfg.get('vector_name', attr)}.pt"
        self.ranges = root / f"ranges_{attr}.pt"
        self.sweep = root / "sweep" / cfg["name"]
        self.figures = root / "figures" / cfg["name"]


def _read_json(rel: str) -> list[dict]:
    with open(project_file(rel), encoding="utf-8") as f:
        return json.load(f)


def load_pairs(cfg: dict, attribute: str | None = None) -> list[dict]:
    """Contrast pairs {id, pos, neg} for an attribute."""
    return _read_json(cfg["attributes"][attribute or cfg["attribute"]]["pairs"])


def load_eval(cfg: dict, attribute: str | None = None) -> list[dict]:
    """Held-out test prompts {id, neutral, pos, neg} for an attribute."""
    return _read_json(cfg["attributes"][attribute or cfg["attribute"]]["eval"])


def load_record(cfg: dict, attribute: str | None = None) -> list[dict]:
    """Prompts {id, prompt} for outcome-labelled vectors (steer.outcome): one prompt, many seeds, sorted by result."""
    return _read_json(cfg["attributes"][attribute or cfg["attribute"]]["record"])


def split_pairs(pairs: list[dict], heldout_fraction: float, seed: int = 0) -> tuple[list[dict], list[dict]]:
    """Deterministic train / held-out split of contrast pairs."""
    order = list(range(len(pairs)))
    random.Random(seed).shuffle(order)
    k = max(1, round(heldout_fraction * len(pairs)))
    heldout = sorted(order[:k])
    train = sorted(order[k:])
    return [pairs[i] for i in train], [pairs[i] for i in heldout]


def all_prompts(cfg: dict) -> list[str]:
    """Every prompt any experiment can use, for encoding once. `encode_attributes` in a config limits it to those
    attributes (a CogVideoX entry is 226 padded tokens, about 2 MB, so its cache holds only what it runs)."""
    prompts: list[str] = [cfg["negative_prompt"]]
    wanted = cfg.get("encode_attributes")
    for attr, a in cfg["attributes"].items():
        if wanted and attr not in wanted:
            continue
        for pair in load_pairs(cfg, attr) if "pairs" in a else []:
            prompts += [pair["pos"], pair["neg"]]
        prompts += [r["prompt"] for r in (load_record(cfg, attr) if "record" in a else [])]
        for item in load_eval(cfg, attr):
            prompts += [item["neutral"], item["pos"], item["neg"]]
    return list(dict.fromkeys(prompts))
