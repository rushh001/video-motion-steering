"""E1b: measure the natural range of each token's projection h . u, for range-capped steering.

Generates natural videos (no steering) for pos and neg prompts of training pairs and samples token projections onto
the unit steering direction at every (step, block). Then:
  hi(s, l) = q-quantile of pos projections        (the most "fast" the model goes on its own)
  lo(s, l) = (1 - q)-quantile of neg projections  (the most "slow")
Re-running skips videos already sampled.

    python -m steer.calibrate --config configs/screening.yaml --text-cache /path/text_embeds.pt
"""
from __future__ import annotations

import argparse
import time

import torch

from .data import Paths, load_config, load_pairs, save_atomic
from .model import check_fingerprint, fingerprint, generate
from .runtime import add_common_args, load_runtime


def quantile_per_site(x: torch.Tensor, q: float) -> torch.Tensor:
    """x: (S, L, N) -> (S, L), one step at a time to stay under torch.quantile's input-size limit."""
    return torch.stack([torch.quantile(x[s], q, dim=-1) for s in range(x.shape[0])])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(ap)
    args = ap.parse_args()

    cfg = load_config(args.config)
    paths = Paths(cfg)
    c = cfg["calibrate"]
    steps = cfg["generation"]["num_inference_steps"]
    vec = torch.load(paths.vectors, map_location="cpu")
    check_fingerprint(vec["settings"], cfg, "Vectors")
    unit = vec["v"] / vec["norm"].clamp_min(1e-12)[..., None]

    train_ids = set(vec["train_ids"])
    pairs = [p for p in load_pairs(cfg) if p["id"] in train_ids][: c["prompts_per_side"]]
    paths.calibration.mkdir(parents=True, exist_ok=True)
    jobs = [(i, pair, side) for side in ("pos", "neg") for i, pair in enumerate(pairs)]
    todo = [j for j in jobs if not (paths.calibration / f"{j[1]['id']}_{j[2]}.pt").exists()]
    print(f"calibration: {len(jobs)} videos, {len(todo)} to do")

    if todo:
        pipe, ctrl, cache, neg = load_runtime(cfg, args)
        for n, (i, pair, side) in enumerate(todo, 1):
            seed = c["seed"] + i
            cond = cache.get(pair[side])
            t0 = time.time()
            with ctrl.session("calibrate", cond=cond, num_steps=steps, unit=unit,
                              tokens_per_site=c["tokens_per_site"], seed=seed):
                generate(pipe, cfg, cond, neg, seed, latent_only=True)
                samples = ctrl.samples.cpu()
            save_atomic(samples, paths.calibration / f"{pair['id']}_{side}.pt")
            print(f"[{n}/{len(todo)}] {pair['id']} {side}  {time.time() - t0:.1f}s", flush=True)

    pos = torch.cat([torch.load(paths.calibration / f"{p['id']}_pos.pt") for p in pairs], dim=-1)
    neg_s = torch.cat([torch.load(paths.calibration / f"{p['id']}_neg.pt") for p in pairs], dim=-1)
    q = float(c["quantile"])
    ranges = {
        "hi": quantile_per_site(pos, q),
        "lo": quantile_per_site(neg_s, 1.0 - q),
        "pos_median": quantile_per_site(pos, 0.5),
        "neg_median": quantile_per_site(neg_s, 0.5),
        "q": q,
        "settings": fingerprint(cfg),
    }
    torch.save(ranges, paths.ranges)
    gap = (ranges["pos_median"] - ranges["neg_median"]).mean()
    print(f"saved {paths.ranges}; mean median gap pos - neg along u: {gap:.3f}")


if __name__ == "__main__":
    main()
