"""Outcome-labelled steering vectors: one direction-free prompt per scene ("the camera pans quickly"), run with many
seeds; each video is labelled by the motion it actually shows (camera panning left vs right), and the vector is the
difference of the two groups' activations.

Prompt-contrast vectors (steer.vectors) capture how the model reads two prompts. When the model ignores the words
that differ ("pans left" / "pans right" at 17 frames), that difference is about wording, not motion, and steering
with it does nothing (camera screening, 3 Nov 2026). Here the prompt is the same, so only the outcome differs.

Every run's activations are centred on its scene's mean before the groups are compared, so scenes that happen to pan
one way more often do not put scene content into the vector. Scenes are split into training and held-out ones; the
held-out scores are how often the sign of a run's centred projection matches its label, and how well the projection
follows the measure over all held-out runs.

Two ways to build the vector (`outcome.method` in the attribute's config):
- diff: mean of the runs labelled + minus mean of the runs labelled -, as for prompt pairs.
- regress: least squares over every run within its scene, activations on the measure with `outcome.controls` (e.g.
  total motion) held fixed. For when one side is rare or the measure goes with how much the video moves: pan on
  4 Nov 2026 gave 58 runs panning left and 4 right, and the diff vector mostly made videos stiller.

    python -m steer.outcome record --config configs/pan.yaml --shard 0/2 --device cuda
    python -m steer.outcome vectors --config configs/pan.yaml       # writes vectors_pan.pt for steer.sweep
    python -m steer.outcome vectors --config configs/pan_reg.yaml   # same runs, method regress: vectors_pan_reg.pt
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import time

import pandas as pd
import torch

from .data import Paths, load_config, load_record, save_atomic, split_pairs
from .model import check_fingerprint, fingerprint, generate


def settings_of(cfg: dict) -> dict:
    a = cfg["attributes"][cfg["attribute"]].get("outcome", {})
    return {"measure": a["measure"], "margin": float(a["margin"]), "seeds": list(cfg["outcome"]["seeds"]),
            "method": a.get("method", "diff"), "controls": list(a.get("controls", []))}


def label(values: pd.Series, margin: float) -> pd.Series:
    """+1 / -1 for runs that moved at least `margin` either way, 0 for the rest (not used)."""
    return (values >= margin).astype(int) - (values <= -margin).astype(int)


def _centre(x: torch.Tensor, scenes: list[str]) -> torch.Tensor:
    """Each run minus the mean of its scene's runs (first dimension = runs)."""
    out = x.clone()
    for s in sorted(set(scenes)):
        idx = [i for i, y in enumerate(scenes) if y == s]
        out[idx] -= x[idx].mean(0)
    return out


def _consistency(per_scene: list[torch.Tensor], unit: torch.Tensor) -> torch.Tensor:
    """Mean cosine between each training scene's own direction and the vector, per (step, block)."""
    if not per_scene:
        return torch.full(unit.shape[:-1], float("nan"))
    return torch.stack([(d * unit).sum(-1) / d.norm(dim=-1).clamp_min(1e-12) for d in per_scene]).mean(0)


def _corr(p: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """Correlation of centred projections p (H, S, L) with a centred series x (H,), per (step, block)."""
    return (p * x[:, None, None]).sum(0) / (p.norm(dim=0) * x.norm()).clamp_min(1e-12)


def _heldout(centred: torch.Tensor, unit: torch.Tensor, labels: torch.Tensor, x: torch.Tensor | None,
             c: torch.Tensor | None, is_train: torch.Tensor) -> dict:
    """Held-out scenes: sign accuracy and effect size on the labelled runs. On all runs, the correlation of the
    projection with the scene-centred measure x, and its leak into each control c (R, C): the partial correlation of
    projection and control once the measure is accounted for, near 0 when the vector carries the measure only."""
    nan = torch.full(unit.shape[:-1], float("nan"))
    held = ~is_train
    proj = (centred[held] * unit).sum(-1)  # (H, S, L)
    lab = labels[held]
    acc = effect = corr = nan
    leak = torch.full((0 if c is None else c.shape[1], *unit.shape[:-1]), float("nan"))
    if (lab != 0).any():
        p, n, pl = proj[lab > 0], proj[lab < 0], proj[lab != 0]
        acc = (torch.sign(pl) == lab[lab != 0].float()[:, None, None]).float().mean(0)
        spread = pl.std(0, unbiased=False).clamp_min(1e-12)
        effect = ((p.mean(0) if len(p) else 0) - (n.mean(0) if len(n) else 0)) / spread
    if x is not None and int(held.sum()) > 2:
        xh, pc = x[held] - x[held].mean(), proj - proj.mean(0)
        corr = _corr(pc, xh)
        if len(leak):
            p_rest = pc - torch.einsum("h,h...->...", xh, pc)[None] / (xh @ xh) * xh[:, None, None]
            for k in range(c.shape[1]):
                ck = c[held, k] - c[held, k].mean()
                leak[k] = _corr(p_rest, ck - (ck @ xh) / (xh @ xh) * xh)
    return {"heldout_pair_acc": acc, "heldout_effect": effect, "heldout_corr": corr, "heldout_leak": leak}


def outcome_vectors(records: torch.Tensor, labels: torch.Tensor, scenes: list[str], train: set[str],
                    measure: torch.Tensor | None = None, controls: torch.Tensor | None = None) -> dict:
    """records (R, S, L, D), labels (R,) in {-1, 0, 1}, scenes (R,): vector and quality map per (step, block). The
    measure and controls (R, C) are only used for the held-out scores."""
    centred = _centre(records, scenes)
    is_train = torch.tensor([x in train for x in scenes])
    pos, neg = (labels > 0) & is_train, (labels < 0) & is_train
    if not pos.any() or not neg.any():
        raise ValueError(f"need runs on both sides in the training scenes: {int(pos.sum())} pos, {int(neg.sum())} neg")
    v = centred[pos].mean(0) - centred[neg].mean(0)
    norm = v.norm(dim=-1)
    unit = v / norm.clamp_min(1e-12)[..., None]

    per_scene = []  # within-scene differences, for scenes with runs on both sides
    for s in sorted(set(scenes)):
        m = torch.tensor([x == s for x in scenes]) & is_train
        if (m & (labels > 0)).any() and (m & (labels < 0)).any():
            per_scene.append(centred[m & (labels > 0)].mean(0) - centred[m & (labels < 0)].mean(0))
    x = None if measure is None else _centre(measure.double(), scenes).float()
    c = None if controls is None else _centre(controls.double(), scenes).float()
    return {"v": v, "norm": norm, "consistency": _consistency(per_scene, unit),
            **_heldout(centred, unit, labels, x, c, is_train),
            "n_pos": int(pos.sum()), "n_neg": int(neg.sum()), "n_heldout": int((~is_train & (labels != 0)).sum()),
            "n_scenes_both": len(per_scene)}


def outcome_regression(records: torch.Tensor, measure: torch.Tensor, controls: torch.Tensor, labels: torch.Tensor,
                       scenes: list[str], train: set[str]) -> dict:
    """Within-scene least squares of the activations on the measure, with controls (R, C) held fixed; every run counts,
    labelled or not. The slope is scaled by the measure gap between the labelled training groups, so the vector is on
    the scale of outcome_vectors' (the activation difference between a typical + and a typical - run); if one side
    never happened, by the spread of the measure (10th to 90th percentile) instead."""
    centred = _centre(records, scenes)
    is_train = torch.tensor([x in train for x in scenes])
    pos, neg = (labels > 0) & is_train, (labels < 0) & is_train
    xm, c = _centre(measure.double(), scenes), _centre(controls.double(), scenes)
    x = xm  # below: only the part of the measure the controls do not explain (Frisch-Waugh)
    if controls.shape[1]:
        x = xm - (c @ torch.linalg.lstsq(c[is_train], xm[is_train, None]).solution).squeeze(1)
    x = x.float()
    if pos.any() and neg.any():
        gap, gap_from = float(measure[pos].double().mean() - measure[neg].double().mean()), "labelled groups"
    else:
        q = torch.quantile(measure[is_train].double(), torch.tensor([0.1, 0.9], dtype=torch.float64))
        gap, gap_from = float(q[1] - q[0]), "10th to 90th percentile"
    xt = x[is_train]
    v = torch.einsum("r,r...->...", xt, centred[is_train]) / (xt @ xt) * gap
    norm = v.norm(dim=-1)
    unit = v / norm.clamp_min(1e-12)[..., None]

    per_scene = []  # each training scene's own slope
    for s in sorted(train):
        m = torch.tensor([y == s for y in scenes])
        if float(x[m] @ x[m]) > 1e-12:
            per_scene.append(torch.einsum("r,r...->...", x[m], centred[m]) / (x[m] @ x[m]))
    return {"v": v, "norm": norm, "consistency": _consistency(per_scene, unit),
            **_heldout(centred, unit, labels, xm.float(), c.float(), is_train),
            "n_pos": int(pos.sum()), "n_neg": int(neg.sum()), "n_heldout": int((~is_train).sum()),
            "n_scenes_both": len(per_scene), "gap": gap, "gap_from": gap_from}


def record(args) -> None:
    from .metrics import FIELDS, MetricSuite
    from .runtime import load_runtime

    cfg = load_config(args.config)
    paths = Paths(cfg)
    paths.activations.mkdir(parents=True, exist_ok=True)
    settings_file = paths.activations / "settings.json"
    if settings_file.exists():
        check_fingerprint(json.loads(settings_file.read_text()), cfg, "Existing activations")
    else:
        settings_file.write_text(json.dumps(fingerprint(cfg), indent=2))
    shard, nshards = (int(x) for x in args.shard.split("/"))
    tag = os.environ.get("VMS_RUN", "")
    csv_path = paths.activations / f"outcomes{'_' + tag if tag else ''}_shard{shard}of{nshards}.csv"
    done = set()
    for f in paths.activations.glob("outcomes*.csv"):
        done |= {(r["id"], int(r["seed"])) for r in csv.DictReader(open(f, newline="", encoding="utf-8"))}
    jobs = [(r, s) for r in load_record(cfg) for s in cfg["outcome"]["seeds"]][shard::nshards]
    todo = [(r, s) for r, s in jobs if (r["id"], s) not in done]
    print(f"{cfg['attribute']}: {len(jobs)} runs, {len(todo)} to do -> {paths.activations}", flush=True)
    if not todo:
        return

    pipe, ctrl, cache, neg = load_runtime(cfg, args)
    metrics = MetricSuite(cfg["metrics"], args.device)
    steps = cfg["generation"]["num_inference_steps"]
    new_file = not csv_path.exists()
    with open(csv_path, "a", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["id", "seed", *FIELDS])
        if new_file:
            writer.writeheader()
        start = time.time()
        for n, (r, seed) in enumerate(todo, 1):
            cond = cache.get(r["prompt"])
            with ctrl.session("collect", cond=cond, num_steps=steps):
                frames = generate(pipe, cfg, cond, neg, seed)
                if ctrl.steps_seen() != steps:
                    raise RuntimeError(f"hooks saw {ctrl.steps_seen()} steps, expected {steps}")
                rec = ctrl.record.cpu()
            scores = metrics.compute(frames, r["prompt"])
            save_atomic(rec, paths.activations / f"{r['id']}_s{seed}.pt")  # before the row, so a row means a file
            writer.writerow({"id": r["id"], "seed": seed, **scores})
            fh.flush()
            m = settings_of(cfg)["measure"]
            eta = (time.time() - start) / n * (len(todo) - n) / 60
            print(f"[{n}/{len(todo)}] {r['id']} s{seed}  {m} {scores[m]:+.3f}  about {eta:.0f} min left", flush=True)


def vectors(args) -> None:
    cfg = load_config(args.config)
    paths = Paths(cfg)
    settings = json.loads((paths.activations / "settings.json").read_text())
    check_fingerprint(settings, cfg, "Activations")
    oc = settings_of(cfg)
    rows = pd.concat([pd.read_csv(f) for f in sorted(paths.activations.glob("outcomes*.csv"))], ignore_index=True)
    rows = rows.drop_duplicates(["id", "seed"]).sort_values(["id", "seed"]).reset_index(drop=True)
    rows["label"] = label(rows[oc["measure"]], oc["margin"])
    scene_ids = sorted(rows["id"].unique())
    train_s, held_s = split_pairs([{"id": s} for s in scene_ids], cfg["collect"]["heldout_fraction"])
    train = {s["id"] for s in train_s}
    records = torch.stack([torch.load(paths.activations / f"{r.id}_s{r.seed}.pt", map_location="cpu").float()
                           for r in rows.itertuples()])
    labels, measure = torch.tensor(rows["label"].to_numpy()), torch.tensor(rows[oc["measure"]].to_numpy())
    counts = rows["label"].value_counts().to_dict()
    print(f"{len(rows)} runs, {oc['measure']} margin {oc['margin']}: {counts.get(1, 0)} pos, {counts.get(-1, 0)} neg, "
          f"{counts.get(0, 0)} unlabelled; method {oc['method']}"
          + (f", controls {', '.join(oc['controls'])}" if oc["controls"] else ""))
    controls = torch.tensor(rows[oc["controls"]].to_numpy(), dtype=torch.float64).reshape(len(rows), -1)
    if oc["method"] == "regress":
        out = outcome_regression(records, measure, controls, labels, rows["id"].tolist(), train)
        print(f"{out['n_scenes_both']} training scenes; measure gap ({out['gap_from']}) {out['gap']:.3f}")
    elif oc["method"] == "diff":
        out = outcome_vectors(records, labels, rows["id"].tolist(), train, measure, controls)
        print(f"{out['n_scenes_both']} training scenes have both")
    else:
        raise ValueError(f"unknown outcome method {oc['method']!r} (diff or regress)")
    save_atomic({**out, "train_ids": sorted(train), "heldout_ids": [s["id"] for s in held_s],
                 "attribute": cfg["attribute"], "settings": settings, "outcome": oc}, paths.vectors)
    acc, corr, cons, norm = out["heldout_pair_acc"], out["heldout_corr"], out["consistency"], out["norm"]
    print(f"saved {paths.vectors}: held-out sign accuracy mean {acc.nanmean():.2f}, best {acc.max():.2f}; "
          f"held-out correlation with {oc['measure']} mean {corr.nanmean():.2f}, best {corr.max():.2f}; "
          f"consistency mean {cons.nanmean():.2f}")
    for name, lk in zip(oc["controls"], out["heldout_leak"]):
        print(f"held-out leak into {name} (partial correlation, 0 = none): mean |r| {lk.abs().nanmean():.2f}")
    order = torch.argsort(torch.nan_to_num(corr, nan=-1.0).flatten(), descending=True)[: args.top]
    print("cleanest sites (step, block): held-out acc / correlation / consistency / effect / |v|")
    for idx in order.tolist():
        s, l = divmod(idx, norm.shape[1])
        print(f"  step {s:2d} block {l:2d}:  {acc[s, l]:.2f} / {corr[s, l]:.2f} / {cons[s, l]:.2f} / "
              f"{out['heldout_effect'][s, l]:.2f} / {norm[s, l]:.2f}")


def main() -> None:
    from .runtime import add_common_args

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    rec = sub.add_parser("record", help="run every record prompt with every seed; save activations and motion")
    add_common_args(rec)
    rec.add_argument("--shard", default="0/1", help="i/n: this process takes every n-th run starting at i")
    vec = sub.add_parser("vectors", help="label the runs by their motion and build the vectors")
    vec.add_argument("--config", required=True)
    vec.add_argument("--top", type=int, default=15)
    args = ap.parse_args()
    (record if args.cmd == "record" else vectors)(args)


if __name__ == "__main__":
    main()
