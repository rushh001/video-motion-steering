"""Build steering vectors from recorded activations, plus a quality map of where the direction is clean.

v(s, l) = mean over training pairs of [reading(pos) - reading(neg)], where a reading is averaged over seeds.
Quality map per (step, block):
  norm               |v|
  consistency        mean cosine between each training pair's difference and v
  heldout_pair_acc   share of held-out pairs whose pos prompt projects higher on v than its neg twin
  heldout_effect     mean / std of that held-out projection difference

No GPU needed.  python -m steer.vectors --config configs/screening.yaml
"""
from __future__ import annotations

import argparse
import json

import torch

from .data import Paths, load_config, load_pairs, split_pairs
from .model import check_fingerprint


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--top", type=int, default=15, help="how many of the cleanest sites to print")
    args = ap.parse_args()

    cfg = load_config(args.config)
    paths = Paths(cfg)
    settings = json.loads((paths.activations / "settings.json").read_text())
    check_fingerprint(settings, cfg, "Activations")
    seeds = cfg["collect"]["seeds"]
    train, held = split_pairs(load_pairs(cfg), cfg["collect"]["heldout_fraction"])

    def reading(pair_id: str, side: str) -> torch.Tensor:
        files = [paths.activations / f"{pair_id}_{side}_s{s}.pt" for s in seeds]
        missing = [f.name for f in files if not f.exists()]
        if missing:
            raise FileNotFoundError(f"missing activations {missing}; run steer.collect first")
        return torch.stack([torch.load(f, map_location="cpu") for f in files]).mean(0)

    diffs = torch.stack([reading(p["id"], "pos") - reading(p["id"], "neg") for p in train])  # (P, S, L, D)
    v = diffs.mean(0)
    norm = v.norm(dim=-1)
    unit = v / norm.clamp_min(1e-12)[..., None]
    consistency = ((diffs * unit).sum(-1) / diffs.norm(dim=-1).clamp_min(1e-12)).mean(0)

    held_proj = torch.stack(
        [((reading(p["id"], "pos") - reading(p["id"], "neg")) * unit).sum(-1) for p in held]
    )  # (H, S, L)
    pair_acc = (held_proj > 0).float().mean(0)
    effect = held_proj.mean(0) / held_proj.std(0, unbiased=False).clamp_min(1e-12)

    torch.save(
        {
            "v": v,
            "norm": norm,
            "consistency": consistency,
            "heldout_pair_acc": pair_acc,
            "heldout_effect": effect,
            "train_ids": [p["id"] for p in train],
            "heldout_ids": [p["id"] for p in held],
            "attribute": cfg["attribute"],
            "settings": settings,
        },
        paths.vectors,
    )
    steps, layers = norm.shape
    print(f"saved {paths.vectors}: {steps} steps x {layers} blocks, {len(train)} train / {len(held)} held-out pairs")

    score = pair_acc + 0.01 * consistency  # rank by held-out accuracy, break ties by consistency
    order = torch.argsort(score.flatten(), descending=True)[: args.top]
    print(f"\ncleanest sites (step, block): held-out acc / consistency / effect / |v|")
    for idx in order.tolist():
        s, l = divmod(idx, layers)
        print(f"  step {s:2d} block {l:2d}:  {pair_acc[s, l]:.2f} / {consistency[s, l]:.2f} / "
              f"{effect[s, l]:.2f} / {norm[s, l]:.2f}")


if __name__ == "__main__":
    main()
