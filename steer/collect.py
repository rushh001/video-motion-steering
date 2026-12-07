"""E1: record block activations for every contrast-pair prompt (no video decode).

For each pair, seed and side (pos/neg), saves a (steps, blocks, 1536) tensor: the mean over all video tokens of each
block's output on the prompt pass. Both prompts in a pair share the seed, so they start from identical noise.
Re-running skips files that already exist.

    python -m steer.collect --config configs/screening.yaml --text-cache /path/text_embeds.pt
"""
from __future__ import annotations

import argparse
import json
import time

from .data import Paths, load_config, load_pairs, save_atomic
from .model import check_fingerprint, fingerprint, generate
from .runtime import add_common_args, load_runtime


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(ap)
    ap.add_argument("--limit", type=int, default=None, help="only the first N pairs (quick test)")
    ap.add_argument("--shard", default="0/1", help="i/n: this process takes every n-th run starting at i")
    args = ap.parse_args()
    shard, nshards = (int(x) for x in args.shard.split("/"))

    cfg = load_config(args.config)
    paths = Paths(cfg)
    paths.activations.mkdir(parents=True, exist_ok=True)
    settings_file = paths.activations / "settings.json"
    if settings_file.exists():
        check_fingerprint(json.loads(settings_file.read_text()), cfg, "Existing activations")
    else:
        settings_file.write_text(json.dumps(fingerprint(cfg), indent=2))

    pairs = load_pairs(cfg)[: args.limit]
    seeds = cfg["collect"]["seeds"]
    steps = cfg["generation"]["num_inference_steps"]
    jobs = [(pair, seed, side) for pair in pairs for seed in seeds for side in ("pos", "neg")][shard::nshards]
    todo = [j for j in jobs if not (paths.activations / f"{j[0]['id']}_{j[2]}_s{j[1]}.pt").exists()]
    print(f"{cfg['attribute']}: {len(jobs)} runs, {len(todo)} to do -> {paths.activations}")
    if not todo:
        return

    pipe, ctrl, cache, neg = load_runtime(cfg, args)
    start = time.time()
    for n, (pair, seed, side) in enumerate(todo, 1):
        out = paths.activations / f"{pair['id']}_{side}_s{seed}.pt"
        cond = cache.get(pair[side])
        t0 = time.time()
        with ctrl.session("collect", cond=cond, num_steps=steps):
            generate(pipe, cfg, cond, neg, seed, latent_only=True)
            if ctrl.steps_seen() != steps:
                raise RuntimeError(f"hooks saw {ctrl.steps_seen()} steps, expected {steps}")
            record = ctrl.record.cpu()
        save_atomic(record, out)
        eta = (time.time() - start) / n * (len(todo) - n) / 60
        print(f"[{n}/{len(todo)}] {out.name}  {time.time() - t0:.1f}s  about {eta:.0f} min left", flush=True)


if __name__ == "__main__":
    main()
