"""E2-E5: generate videos under each steering condition and score them.

For every test prompt and seed it first makes the unsteered reference video (neutral prompt, alpha = 0), then:
  steer       method (add / norm / cap) x vector mode x block group x step window x alpha
  prompt_pos  the minimally edited "very fast" prompt, no steering
  prompt_neg  the "very slowly" prompt, no steering
  text_emb    neutral prompt with alpha * (mean text-feature difference) added to its real tokens
  tokendial   TokenDial's released motion slider (steer/tokendial.py) at rgb_cfg_scale = -alpha, so + = faster
One CSV row per video. Re-running skips rows already written (in any results*.csv), so a stopped Kaggle session can
resume. Use --shard i/n to split the remaining work across GPUs (e.g. T4 x2: --shard 0/2 --device cuda:0 and
--shard 1/2 --device cuda:1): every process assigns the same (prompt, seed) groups the same way, largest first to the
least-loaded shard. With VMS_RUN set (the Kaggle stage runner sets it), rows go to results_<run>_shard<i>of<n>.csv,
so outputs of runs that ran side by side can be merged without overwriting each other.

    python -m steer.sweep --config configs/screening.yaml --text-cache /path/text_embeds.pt
"""
from __future__ import annotations

import argparse
import csv
import math
import os
import time
from pathlib import Path

import torch

from . import ops
from .data import Paths, load_config, load_eval, load_pairs
from .model import check_fingerprint, generate
from .runtime import add_common_args, load_runtime

ROW_FIELDS = ["key", "attribute", "experiment", "prompt_id", "seed", "kind", "method", "vector_mode", "layers",
              "window", "alpha", "seconds", "edits", "nonfinite"]


def build_conditions(cfg: dict) -> list[dict]:
    sw = cfg["sweep"]
    if sw.get("configs"):
        places = [(f"b{min(c['layers']):02d}-{max(c['layers']):02d}", list(c["layers"]), tuple(c["window"]))
                  for c in sw["configs"]]
    else:
        places = [(name, list(layers), tuple(window))
                  for name, layers in sw["layer_groups"].items() for window in sw["step_windows"]]
    conds = []
    for method in sw["methods"]:
        for mode in sw.get("vector_modes", ["per_step"]):
            if method == "cap" and mode != "per_step":
                continue  # capping ranges are measured per step
            for name, layers, window in places:
                for alpha in sw["alphas"]:
                    conds.append({"kind": "steer", "method": method, "vector_mode": mode, "layers_name": name,
                                  "layers": layers, "window": window, "alpha": float(alpha)})
    for b in sw.get("baselines", []):
        if b in ("prompt_pos", "prompt_neg"):
            conds.append({"kind": b})
        elif b == "text_emb":
            conds += [{"kind": "text_emb", "alpha": float(a)} for a in sw.get("text_alphas", [1.0])]
        elif b == "tokendial":  # TokenDial's learned motion slider; alpha = -rgb_cfg_scale, so + = faster as for steering
            conds += [{"kind": "tokendial", "alpha": float(a)} for a in sw["tokendial_alphas"]]
        else:
            raise ValueError(f"unknown baseline {b!r}")
    return conds


def cond_key(prompt_id: str, seed: int, c: dict | None) -> str:
    if c is None:
        return f"{prompt_id}|s{seed}|base"
    if c["kind"] == "steer":
        w = f"{c['window'][0]:.2f}-{c['window'][1]:.2f}"
        return f"{prompt_id}|s{seed}|{c['method']}|{c['vector_mode']}|{c['layers_name']}|w{w}|a{c['alpha']:+.2f}"
    if c["kind"] in ("text_emb", "tokendial"):
        return f"{prompt_id}|s{seed}|{c['kind']}|a{c['alpha']:+.2f}"
    return f"{prompt_id}|s{seed}|{c['kind']}"


def read_done(folder: Path) -> set[str]:
    """Keys in any shard's results, so a re-run with a different shard count never redoes a video."""
    done = set()
    for path in folder.glob("results*.csv"):
        with open(path, newline="", encoding="utf-8") as f:
            done |= {row["key"] for row in csv.DictReader(f)}
    return done


def assign_groups(cost: dict, nshards: int) -> list[list]:
    """Split work groups over shards: largest first, each to the least-loaded shard. Deterministic, so every process
    computes the same split from the same finished results."""
    shards, load = [[] for _ in range(nshards)], [0] * nshards
    for group, c in sorted(cost.items(), key=lambda kv: (-kv[1], kv[0])):
        i = min(range(nshards), key=lambda j: (load[j], j))
        shards[i].append(group)
        load[i] += c
    return shards


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(ap)
    ap.add_argument("--shard", default="0/1", help="i/n: this process takes shard i of the remaining work")
    ap.add_argument("--no-videos", action="store_true", help="do not save mp4 files")
    args = ap.parse_args()

    cfg = load_config(args.config)
    paths = Paths(cfg)
    sw = cfg["sweep"]
    shard, nshards = (int(x) for x in args.shard.split("/"))
    first = sw.get("prompt_offset", 0)  # confirm on prompts that screening did not choose places on
    prompts = load_eval(cfg)[first: first + sw["n_prompts"]]
    conds = build_conditions(cfg)
    steps = cfg["generation"]["num_inference_steps"]
    paths.sweep.mkdir(parents=True, exist_ok=True)
    video_dir = paths.sweep / "videos"
    save_videos = sw.get("save_videos", True) and not args.no_videos
    if save_videos:
        video_dir.mkdir(exist_ok=True)
    run_tag = os.environ.get("VMS_RUN", "")
    csv_path = paths.sweep / (f"results_{run_tag}_shard{shard}of{nshards}.csv" if run_tag
                              else f"results_shard{shard}of{nshards}.csv")
    done = read_done(paths.sweep)

    groups = [(p, s) for p in prompts for s in sw["seeds"]]
    total = len(groups) * (len(conds) + 1)
    cost = {}
    for p, s in groups:
        todo = sum(cond_key(p["id"], s, c) not in done for c in [None, *conds])
        if todo:  # + 1 when the reference video is done: it is regenerated, not re-scored
            cost[(p["id"], s)] = todo + (cond_key(p["id"], s, None) in done)
    mine = set(assign_groups(cost, nshards)[shard])
    groups = [(p, s) for p, s in groups if (p["id"], s) in mine]
    pending = sum(1 for p, s in groups for c in [None, *conds] if cond_key(p["id"], s, c) not in done)
    print(f"{cfg['name']} / {cfg['attribute']}: {len(prompts)} prompts x {len(sw['seeds'])} seeds x "
          f"{len(conds) + 1} conditions = {total} videos; shard {shard}/{nshards} takes {len(groups)} groups, "
          f"{pending} videos to do -> {csv_path}")
    if not pending:
        return

    needs_vectors = any(c["kind"] == "steer" for c in conds)
    needs_ranges = any(c.get("method") == "cap" for c in conds)
    vectors = shared = ranges = None
    # vectors_any_length: steer clips of another length with vectors recorded at 17 frames (no new recordings)
    ignore = ("num_frames",) if sw.get("vectors_any_length") else ()
    if needs_vectors:
        vec = torch.load(paths.vectors, map_location="cpu")
        check_fingerprint(vec["settings"], cfg, "Vectors", ignore)
        vectors = vec["v"]
        shared = vectors.mean(0)  # (L, D): one vector per block
    if needs_ranges:
        ranges = torch.load(paths.ranges, map_location="cpu")
        check_fingerprint(ranges["settings"], cfg, "Ranges", ignore)

    from diffusers.utils import export_to_video

    from .metrics import FIELDS, MetricSuite

    pipe, ctrl, cache, neg = load_runtime(cfg, args)
    metrics = MetricSuite(cfg["metrics"], args.device)
    text_dir = None
    if any(c["kind"] == "text_emb" for c in conds):
        vec_ids = set(torch.load(paths.vectors, map_location="cpu")["train_ids"]) if paths.vectors.exists() else None
        pairs = [p for p in load_pairs(cfg) if vec_ids is None or p["id"] in vec_ids]
        text_dir = cache.direction(pairs)
    dial = None
    if any(c["kind"] == "tokendial" for c in conds):
        from .data import project_file
        from .tokendial import TokenDial, load_token

        dial = TokenDial(pipe.transformer, load_token(project_file(cfg["tokendial"]["checkpoint"])))

    new_file = not csv_path.exists()
    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=ROW_FIELDS + list(FIELDS))
        if new_file:
            writer.writeheader()

        def run(item: dict, seed: int, c: dict | None):
            neutral = item["neutral"]
            ctrl_info = {"edits": 0, "nonfinite": 0}
            t0 = time.time()
            if c is None or c["kind"] in ("prompt_pos", "prompt_neg"):
                prompt = neutral if c is None else item["pos" if c["kind"] == "prompt_pos" else "neg"]
                frames = generate(pipe, cfg, cache.get(prompt), neg, seed)
            elif c["kind"] == "text_emb":
                frames = generate(pipe, cfg, cache.get(neutral, shift=c["alpha"] * text_dir), neg, seed)
            elif c["kind"] == "tokendial":
                cond = cache.get(neutral)
                with dial.session(cond=cond, scale=-c["alpha"], guidance=cfg["generation"]["guidance_scale"]):
                    frames = generate(pipe, cfg, cond, neg, seed)
                    ctrl_info = {"edits": dial.extra_passes, "nonfinite": 0}
            else:
                cond = cache.get(neutral)
                vecs = vectors if c["vector_mode"] == "per_step" else shared
                with ctrl.session("steer", cond=cond, num_steps=steps, vectors=vecs, method=c["method"],
                                  # alpha is the total push over the group: each block's output already carries
                                  # what earlier blocks added, so k blocks at alpha each would push about k * alpha
                                  alpha=c["alpha"] / (len(c["layers"]) if sw.get("alpha_split", True) else 1),
                                  layers=c["layers"], steps=ops.step_window(c["window"], steps),
                                  branches=sw.get("branches", ["cond"]),
                                  lo=ranges["lo"] if ranges else None, hi=ranges["hi"] if ranges else None):
                    frames = generate(pipe, cfg, cond, neg, seed)
                    ctrl_info = {"edits": ctrl.edits, "nonfinite": ctrl.nonfinite}
            return frames, time.time() - t0, ctrl_info

        n = 0
        start = time.time()
        for item, seed in groups:
            todo = [c for c in [None, *conds] if cond_key(item["id"], seed, c) not in done]
            if not todo:
                continue
            base_frames, base_sec, _ = run(item, seed, None)  # reference video; cheap to regenerate exactly
            for c in todo:
                key = cond_key(item["id"], seed, c)
                if c is None:
                    frames, sec, info = base_frames, base_sec, {"edits": 0, "nonfinite": 0}
                else:
                    frames, sec, info = run(item, seed, c)
                scores = metrics.compute(frames, item["neutral"], ref=None if c is None else base_frames)
                if save_videos:
                    export_to_video([fr / 255.0 for fr in frames], str(video_dir / (key.replace("|", "__") + ".mp4")),
                                    fps=cfg["generation"]["fps"])
                row = {
                    "key": key, "attribute": cfg["attribute"], "experiment": cfg["name"], "prompt_id": item["id"],
                    "seed": seed, "kind": "base" if c is None else c["kind"],
                    "method": "" if c is None else c.get("method", ""),
                    "vector_mode": "" if c is None else c.get("vector_mode", ""),
                    "layers": "" if c is None else c.get("layers_name", ""),
                    "window": "" if c is None or "window" not in c else f"{c['window'][0]}-{c['window'][1]}",
                    "alpha": 0.0 if c is None else c.get("alpha", math.nan),
                    "seconds": round(sec, 1), **info, **scores,
                }
                writer.writerow(row)
                f.flush()
                done.add(key)
                n += 1
                eta = (time.time() - start) / n * (pending - n) / 60
                print(f"[{n}/{pending}] {key}  motion {scores['motion']:.2f}  warp {scores['warp_err']:.4f}  "
                      f"{sec:.0f}s  about {eta:.0f} min left", flush=True)


if __name__ == "__main__":
    main()
