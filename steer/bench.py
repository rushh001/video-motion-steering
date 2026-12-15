"""E0: measure real seconds per video and peak GPU memory, then project the GPU budget for every config.

    python -m steer.bench --config configs/default.yaml --text-cache /path/text_embeds.pt
"""
from __future__ import annotations

import argparse
import time

import torch

from .data import load_config, load_eval, load_pairs, output_root
from .model import generate
from .runtime import add_common_args, load_runtime
from .sweep import build_conditions

BUDGET_CONFIGS = ["configs/screening.yaml", "configs/confirm.yaml", "configs/shared_vector.yaml"]


def save_sample(frames, fps: int, name: str) -> None:
    """Write the benchmark video and a strip of first / middle / last frames, for a visual sanity check."""
    import numpy as np
    from diffusers.utils import export_to_video
    from PIL import Image

    out = output_root() / "bench"
    out.mkdir(parents=True, exist_ok=True)
    export_to_video([f / 255.0 for f in frames], str(out / f"sample_{name}.mp4"), fps=fps)
    picks = [frames[0], frames[len(frames) // 2], frames[-1]]
    strip = Image.fromarray(np.concatenate(picks, axis=1))
    strip.thumbnail((1500, 1500))
    strip.save(out / f"sample_frames_{name}.png")
    print(f"  saved {out / f'sample_{name}.mp4'} and sample_frames_{name}.png")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(ap)
    args = ap.parse_args()
    cfg = load_config(args.config)

    pipe, ctrl, cache, neg = load_runtime(cfg, args)
    cond = cache.get(load_eval(cfg)[0]["neutral"])
    generate(pipe, cfg, cond, neg, seed=0, latent_only=True)  # warm-up (kernel selection, allocations)

    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    generate(pipe, cfg, cond, neg, seed=1, latent_only=True)
    t_latent = time.time() - t0
    t0 = time.time()
    frames = generate(pipe, cfg, cond, neg, seed=1)
    t_full = time.time() - t0
    peak = torch.cuda.max_memory_allocated() / 2**30

    g = cfg["generation"]
    print(f"\n{g['width']}x{g['height']}, {g['num_frames']} frames, {g['num_inference_steps']} steps, "
          f"guidance {g['guidance_scale']}  ->  frames {frames.shape}")
    print(f"  pixel mean {frames.mean():.1f}  std {frames.std():.1f}  (all-black or flat output would show ~0 std)")
    save_sample(frames, g["fps"], cfg["name"])
    print(f"  without decode: {t_latent:6.1f} s   with decode: {t_full:6.1f} s   peak GPU memory: {peak:.1f} GB")

    print("\nprojected GPU-hours (videos x measured time; metrics not included):")
    n_collect = len(load_pairs(cfg)) * len(cfg["collect"]["seeds"]) * 2
    n_calib = 2 * cfg["calibrate"]["prompts_per_side"]
    print(f"  collect   {n_collect:5d} runs   {n_collect * t_latent / 3600:5.1f} h")
    print(f"  calibrate {n_calib:5d} runs   {n_calib * t_latent / 3600:5.1f} h")
    for path in BUDGET_CONFIGS:
        c = load_config(path)
        n = c["sweep"]["n_prompts"] * len(c["sweep"]["seeds"]) * (len(build_conditions(c)) + 1)
        print(f"  {c['name']:<13} {n:5d} videos {n * t_full / 3600:5.1f} h")


if __name__ == "__main__":
    main()
