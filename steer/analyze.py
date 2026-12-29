"""Figures and summary tables. Runs on the laptop (no GPU).

  quality_map.png     where the direction is clean: held-out accuracy and consistency per (step, block)
  screen_effect.png   change in motion vs the unsteered video, block group x step window (one panel per method/alpha)
  dose_response.png   alpha vs motion per method and place, with the prompt baselines for comparison
  iso_motion.png      artifacts and scene change at matched added motion, per place and method
  preservation.png    scene change (LPIPS) vs change in motion, per method
  summary.md          the strongest conditions, per-method averages, the matched-motion comparison (H2) and steering
                      vs the prompt edit at the prompt's own speed (H3)

Intervals are 95% bootstrap intervals over prompts: seeds and conditions of one prompt are averaged first, so they
are not counted as independent evidence.

"Motion" above is the attribute's target metric: overall motion for speed, subject motion for amount of motion, and
signed camera pan for camera (set per attribute under `analysis` in configs/default.yaml).

    python -m steer.analyze --config configs/screening.yaml
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .data import Paths, load_config  # noqa: E402

UNIT = ["prompt_id", "seed"]
ISO_METRICS = ("warp_err", "lpips_mean", "dino_cos", "clip")
BROKEN_DINO = 0.5                    # a video counts as broken if its scene is mostly replaced (DINO below this) ...
BROKEN_WARP_RATIO = 4.0              # ... or it has over this many times the unsteered video's warping error
LABELS = {"motion": "motion (% width / frame)",
          "motion_obj": "subject motion, camera removed (% width / frame)",
          "cam_dx": "camera pan, + = pans left (% width / frame)",
          "cam_zoom": "flow away from the centre, + = camera moves forward (% width / frame)"}


@dataclass(frozen=True)
class Target:
    """The metric a direction should move, and the levels the matched comparisons use."""
    col: str = "motion"
    plus: tuple = (0.5, 1.0, 2.0, 4.0)  # added to the unsteered value
    minus: tuple = (0.25, 0.5)          # taken away: fractions of the unsteered value, or amounts if not relative
    relative_minus: bool = True
    min_base: float = 0.5               # relative only: below this the unsteered video is too still to reduce

    @property
    def label(self) -> str:
        return LABELS.get(self.col, self.col)


TARGET = Target()  # speed; main() sets the configured attribute's target


def target_for(cfg: dict) -> Target:
    a = cfg["attributes"][cfg["attribute"]].get("analysis", {})
    return Target(col=a.get("target", "motion"), plus=tuple(a.get("plus", Target.plus)),
                  minus=tuple(a.get("minus", Target.minus)), relative_minus=a.get("relative_minus", True),
                  min_base=a.get("min_base", Target.min_base))


def bootstrap_ci(values, n: int = 1000, seed: int = 0, groups=None) -> tuple[float, float, float]:
    """Mean and 95% interval. With groups (prompt ids), values are averaged per group first and groups are resampled."""
    values = np.asarray(values, dtype=float)
    if groups is not None:
        values = pd.Series(values).groupby(np.asarray(groups)).mean().to_numpy()
    values = values[~np.isnan(values)]
    if len(values) == 0:
        return (np.nan, np.nan, np.nan)
    rng = np.random.default_rng(seed)
    means = rng.choice(values, size=(n, len(values)), replace=True).mean(1)
    return float(values.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def family(row) -> str:
    if row["kind"] == "steer":
        return row["method"] if row["vector_mode"] in ("per_step", "") else f"{row['method']}-{row['vector_mode']}"
    return row["kind"]


def place(row) -> str:
    return f"{row['layers']} w{row['window']}" if row["kind"] == "steer" else row["kind"]


def _curves(df: pd.DataFrame):
    """Yield (prompt_id, seed, family, place, sign, base, motions, points) for every alpha curve.

    A curve is the unsteered video (alpha 0) plus the videos on one side of alpha 0, in order of |alpha|, cut where
    motion stops moving the steered way: past that point the video is breaking, not speeding up or slowing down.
    """
    base = df[df["kind"] == "base"].set_index(UNIT)
    steered = df[df["kind"].isin(["steer", "text_emb", "tokendial"])]
    for (pid, seed, fam, plc), g in steered.groupby(["prompt_id", "seed", "family", "place"]):
        if (pid, seed) not in base.index:
            continue
        b = base.loc[(pid, seed)]
        col = TARGET.col
        # the unsteered video is its own reference (LPIPS 0, DINO 1); other metrics (also VBench's) are its own scores
        start = {col: b[col], **{k: b[k] for k in ISO_METRICS}, "lpips_mean": 0.0, "dino_cos": 1.0}
        for sign in (1, -1):
            side = g[np.sign(g["alpha"]) == sign]
            if side.empty:
                continue
            kept = [start]
            for p in side.iloc[np.argsort(side["alpha"].abs().to_numpy())].to_dict("records"):
                if sign * (p[col] - kept[-1][col]) <= 0:
                    break
                kept.append(p)
            if len(kept) > 1:
                yield pid, seed, fam, plc, sign, b, np.array([p[col] for p in kept]), kept


def _interp(motions: np.ndarray, points: list[dict], target: float) -> dict | None:
    """Metrics at one motion level by linear interpolation along a cut curve; None if the curve does not reach it."""
    if not motions.min() <= target <= motions.max():
        return None
    order = np.argsort(motions)
    return {k: float(np.interp(target, motions[order], np.array([p[k] for p in points], dtype=float)[order]))
            for k in ISO_METRICS}


def matched_motion(df: pd.DataFrame) -> pd.DataFrame:
    """Metrics of every method at fixed motion targets, one row per prompt, seed, family, place and target.

    Up: the unsteered value plus TARGET.plus. Down: the unsteered value minus TARGET.minus of it (relative, only for
    videos whose unsteered value is at least TARGET.min_base) or minus TARGET.minus (absolute, e.g. camera pan).
    Nothing is extrapolated, so a method that cannot reach a target (capping, by design) has fewer rows there.
    """
    rows = []
    col = TARGET.col
    for pid, seed, fam, plc, sign, b, motions, points in _curves(df):
        if sign > 0:
            targets = [(f"+{t:g}", b[col] + t) for t in TARGET.plus]
        elif not TARGET.relative_minus:
            targets = [(f"-{t:g}", b[col] - t) for t in TARGET.minus]
        elif b[col] >= TARGET.min_base:
            targets = [(f"-{t:.0%}", b[col] * (1 - t)) for t in TARGET.minus]
        else:
            continue
        for label, motion in targets:
            hit = _interp(motions, points, motion)
            if hit:
                rows.append({"prompt_id": pid, "seed": seed, "family": fam, "place": plc, "target": label, **hit})
    return pd.DataFrame(rows)


def prompt_matched(df: pd.DataFrame) -> pd.DataFrame:
    """Each method at the motion the prompt edit reached for the same prompt and seed, minus the prompt edit itself.

    "very fast" (prompt_pos) is matched on the speeding-up side, "very slowly" (prompt_neg) on the slowing side, and
    only where the prompt edit actually moved motion that way.
    """
    edits = df[df["kind"].isin(["prompt_pos", "prompt_neg"])].set_index(UNIT + ["kind"])
    rows = []
    for pid, seed, fam, plc, sign, b, motions, points in _curves(df):
        kind = "prompt_pos" if sign > 0 else "prompt_neg"
        if (pid, seed, kind) not in edits.index:
            continue
        e = edits.loc[(pid, seed, kind)]
        if sign * (e[TARGET.col] - b[TARGET.col]) <= 0:
            continue
        hit = _interp(motions, points, e[TARGET.col])
        if hit:
            rows.append({"prompt_id": pid, "seed": seed, "family": fam, "place": plc, "edit": kind,
                         **{k: hit[k] - e[k] for k in ISO_METRICS}})
    return pd.DataFrame(rows)


def _ci_cell(values, groups) -> str:
    m, lo, hi = bootstrap_ci(values, groups=groups)
    return "n/a" if np.isnan(m) else f"{m:.3f} [{lo:.3f}, {hi:.3f}]"


def robustness_table(df: pd.DataFrame) -> list[str]:
    """summary.md section: every method at the same alpha, including how often the video breaks (over-dialling)."""
    s = df[(df["kind"] == "steer") & (df["alpha"] > 0)].copy()
    if s.empty:
        return []
    s["broken"] = ((s["dino_cos"] < BROKEN_DINO) | (s["warp_err"] > BROKEN_WARP_RATIO * s["warp_err_base"])).astype(float)
    lines = ["## Same strength: what over-dialling does", "",
             f"Broken: DINO below {BROKEN_DINO} or warping error above {BROKEN_WARP_RATIO:g}x the unsteered video's. "
             "n = prompts.", "",
             f"| place | alpha | family | n | change in {TARGET.col} | warp_err | DINO | CLIP | broken |",
             "|---|---|---|---|---|---|---|---|---|"]
    for (plc, alpha, fam), g in s.groupby(["place", "alpha", "family"]):
        cells = [_ci_cell(g[k], g["prompt_id"]) for k in (f"d_{TARGET.col}", "warp_err", "dino_cos", "clip", "broken")]
        lines.append(f"| {plc} | {alpha:+g} | {fam} | {g['prompt_id'].nunique()} | " + " | ".join(cells) + " |")
    return lines + [""]


def iso_tables(df: pd.DataFrame) -> list[str]:
    """summary.md sections for H2 (methods at matched motion) and H3 (steering vs the prompt edit)."""
    lines = []
    iso = matched_motion(df)
    if not iso.empty:
        down = (f"or minus x% of it (only videos with an unsteered value >= {TARGET.min_base})" if TARGET.relative_minus
                else "or minus x")
        lines += ["## Matched motion (H2)", "",
                  f"Each method's metrics where its alpha curve reaches the same {TARGET.label}: the unsteered value "
                  f"plus +x, {down}. n = prompts. Paired differences use the videos where both methods reach the "
                  "target.", ""]
        lines += ["| place | target | family | n | warp_err | LPIPS | DINO | CLIP |", "|---|---|---|---|---|---|---|---|"]
        for (plc, tgt, fam), g in iso.groupby(["place", "target", "family"]):
            cells = [_ci_cell(g[k], g["prompt_id"]) for k in ISO_METRICS]
            lines.append(f"| {plc} | {tgt} | {fam} | {g['prompt_id'].nunique()} | " + " | ".join(cells) + " |")
        key = ["prompt_id", "seed", "place", "target"]
        ref = iso[iso["family"] == "add"]
        pairs = [f for f in iso["family"].unique() if f != "add"]
        paired = []
        for fam in pairs:
            j = iso[iso["family"] == fam].merge(ref, on=key, suffixes=("", "_add"))
            for (plc, tgt), g in j.groupby(["place", "target"]):
                cells = [_ci_cell(g[k] - g[f"{k}_add"], g["prompt_id"]) for k in ISO_METRICS]
                paired.append(f"| {plc} | {tgt} | {fam} − add | {g['prompt_id'].nunique()} | " + " | ".join(cells) + " |")
        # methods without a step window (text-embedding steering, TokenDial) against addition at each steered place
        for fam in [f for f in ("text_emb", "tokendial") if f in pairs]:
            j = iso[iso["family"] == fam].drop(columns="place").merge(ref, on=["prompt_id", "seed", "target"],
                                                                      suffixes=("", "_add"))
            for (plc, tgt), g in j.groupby(["place", "target"]):
                cells = [_ci_cell(g[k] - g[f"{k}_add"], g["prompt_id"]) for k in ISO_METRICS]
                paired.append(f"| {plc} | {tgt} | {fam} − add | {g['prompt_id'].nunique()} | " + " | ".join(cells) + " |")
        if paired:
            lines += ["", "Paired differences against plain addition (negative warp_err / LPIPS and positive DINO / "
                      "CLIP favour the other method):", "",
                      "| place | target | comparison | n | Δwarp_err | ΔLPIPS | ΔDINO | ΔCLIP |",
                      "|---|---|---|---|---|---|---|---|", *paired]
        lines.append("")
    pm = prompt_matched(df)
    if not pm.empty:
        lines += ["## Steering vs the prompt edit at the prompt's own speed (H3)", "",
                  "Each method interpolated at the motion that \"very fast\" (prompt_pos) or \"very slowly\" (prompt_neg) "
                  "reached for the same prompt and seed, minus the prompt edit's own metrics. Negative ΔLPIPS and "
                  "positive ΔDINO mean steering kept the scene better.", "",
                  "| edit | place | family | n | Δwarp_err | ΔLPIPS | ΔDINO | ΔCLIP |", "|---|---|---|---|---|---|---|---|"]
        for (edit, plc, fam), g in pm.groupby(["edit", "place", "family"]):
            cells = [_ci_cell(g[k], g["prompt_id"]) for k in ISO_METRICS]
            lines.append(f"| {edit} | {plc} | {fam} | {g['prompt_id'].nunique()} | " + " | ".join(cells) + " |")
        col = TARGET.col
        edits = df[df["kind"].isin(["prompt_pos", "prompt_neg"])].merge(
            df[df["kind"] == "base"][UNIT + [col]], on=UNIT, suffixes=("", "_b"))
        moved = {k: int(((g[col] - g[f"{col}_b"]) * (1 if k == "prompt_pos" else -1) > 0).sum())
                 for k, g in edits.groupby("kind")}
        lines += ["", f"Videos where the prompt edit moved {col} the intended way: "
                  + ", ".join(f"{k} {v} of {len(edits[edits['kind'] == k])}" for k, v in moved.items()), ""]
    return lines


def load_results(paths: Paths) -> pd.DataFrame:
    files = sorted(paths.sweep.glob("results*.csv"))
    if not files:
        raise FileNotFoundError(f"no results in {paths.sweep}; run steer.sweep first")
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True).drop_duplicates("key")
    df = df.fillna({"method": "", "vector_mode": "", "layers": "", "window": ""})
    cols = [c for c in ("motion", "motion_obj", "cam_dx", "cam_zoom", "warp_err") if c in df]  # cam_zoom since 3 Nov
    base = df[df["kind"] == "base"][UNIT + cols].rename(columns={m: f"{m}_base" for m in cols})
    df = df.merge(base, on=UNIT, how="left")
    for m in cols:
        df[f"d_{m}"] = df[m] - df[f"{m}_base"]
    df["family"] = df.apply(family, axis=1)
    df["place"] = df.apply(place, axis=1)
    return df


def plot_quality_map(paths: Paths) -> None:
    import torch

    if not paths.vectors.exists():
        return
    vec = torch.load(paths.vectors, map_location="cpu")
    panels = [("heldout_pair_acc", "held-out pair accuracy"), ("consistency", "pair consistency (cosine)"),
              ("norm", "|v|")]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), constrained_layout=True)
    for ax, (k, title) in zip(axes, panels):
        im = ax.imshow(vec[k].numpy(), aspect="auto", origin="upper", cmap="viridis")
        ax.set_title(title)
        ax.set_xlabel("block")
        ax.set_ylabel("denoising step")
        fig.colorbar(im, ax=ax)
    fig.suptitle(f"Where the {vec['attribute']} direction is clean")
    fig.savefig(paths.figures / "quality_map.png", dpi=150)
    plt.close(fig)


def plot_screen(df: pd.DataFrame, paths: Paths) -> None:
    s = df[df["kind"] == "steer"]
    if s.empty or s["layers"].nunique() < 2 or s["window"].nunique() < 2:
        return
    combos = s.groupby(["family", "alpha"]).size().index.tolist()
    fig, axes = plt.subplots(1, len(combos), figsize=(5 * len(combos), 4), constrained_layout=True, squeeze=False)
    for ax, (fam, alpha) in zip(axes[0], combos):
        t = s[(s["family"] == fam) & (s["alpha"] == alpha)].pivot_table(
            index="layers", columns="window", values=f"d_{TARGET.col}", aggfunc="mean")
        span = {w: [float(x) for x in w.split("-")] for w in t.columns}
        t = t[sorted(t.columns, key=lambda w: (span[w][1] - span[w][0] > 0.999, span[w][0]))]  # "all steps" last
        lim = np.nanmax(np.abs(t.values)) or 1.0
        im = ax.imshow(t.values, cmap="RdBu_r", vmin=-lim, vmax=lim, aspect="auto")
        ax.set_xticks(range(len(t.columns)), t.columns, rotation=45, ha="right")
        ax.set_yticks(range(len(t.index)), t.index)
        ax.set_title(f"{fam}, alpha {alpha:+g}: change in {TARGET.col}")
        fig.colorbar(im, ax=ax, label=TARGET.label)
    fig.savefig(paths.figures / "screen_effect.png", dpi=150)
    plt.close(fig)


def plot_steps(df: pd.DataFrame, paths: Paths) -> None:
    """One block group, many step windows (configs/stepmap.yaml): change in motion and glitches against the window."""
    s = df[df["kind"] == "steer"]
    if s.empty or s["layers"].nunique() != 1 or s["window"].nunique() < 4:
        return
    starts = {w: float(w.split("-")[0]) for w in s["window"].unique()}
    windows = sorted((w for w in starts if w != "0.0-1.0"), key=starts.get)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), constrained_layout=True)
    for ax, (col, label) in zip(axes, [(f"d_{TARGET.col}", f"change in {TARGET.label}"),
                                       ("d_warp_err", "change in warping error")]):
        for alpha, g in s.groupby("alpha"):
            stats = [bootstrap_ci(g[g["window"] == w][col], groups=g[g["window"] == w]["prompt_id"]) for w in windows]
            m = np.array([x[0] for x in stats])
            ax.errorbar(range(len(windows)), m, yerr=[m - [x[1] for x in stats], [x[2] for x in stats] - m],
                        marker="o", capsize=3, label=f"alpha {alpha:+g}")
        ax.axhline(0, color="gray", linewidth=0.8)
        ax.set_xticks(range(len(windows)), windows, rotation=45, ha="right")
        ax.set_xlabel("steered steps (fraction of the schedule)")
        ax.set_ylabel(label)
        ax.legend(fontsize=7)
    fig.suptitle(f"Which steps set {TARGET.col}: {s['layers'].iloc[0]}")
    fig.savefig(paths.figures / "step_map.png", dpi=150)
    plt.close(fig)


def plot_dose(df: pd.DataFrame, paths: Paths) -> None:
    s = df[df["kind"] == "steer"]
    if s.empty:
        return
    fig, ax = plt.subplots(figsize=(8, 5), constrained_layout=True)
    for (fam, layers, window), g in s.groupby(["family", "layers", "window"]):
        if g["alpha"].nunique() < 3:
            continue
        a = sorted(g["alpha"].unique())
        stats = [bootstrap_ci(g[g["alpha"] == x][TARGET.col], groups=g[g["alpha"] == x]["prompt_id"]) for x in a]
        mean = [x[0] for x in stats]
        ax.errorbar(a, mean, yerr=[[m - x[1] for m, x in zip(mean, stats)], [x[2] - m for m, x in zip(mean, stats)]],
                    marker="o", capsize=3, label=f"{fam} {layers} w{window}")
    for kind, style in (("base", "-"), ("prompt_pos", "--"), ("prompt_neg", ":")):
        v = df[df["kind"] == kind][TARGET.col]
        if len(v):
            ax.axhline(v.mean(), color="gray", linestyle=style, label=f"{kind} (mean)")
    ax.set_xlabel("alpha (units of |v|)")
    ax.set_ylabel(TARGET.label)
    ax.legend(fontsize=7)
    fig.savefig(paths.figures / "dose_response.png", dpi=150)
    plt.close(fig)


def plot_iso(df: pd.DataFrame, paths: Paths, min_prompts: int = 3) -> None:
    iso = matched_motion(df)
    if iso.empty:
        return
    iso = iso[iso["target"].str.startswith("+")]
    places = sorted(iso["place"].unique())
    if not places:
        return
    rows = [("warp_err", "warping error (lower = fewer artifacts)"), ("lpips_mean", "LPIPS vs unsteered (lower = scene kept)")]
    fig, axes = plt.subplots(len(rows), len(places), figsize=(5 * len(places), 7), constrained_layout=True,
                             squeeze=False)
    xs = [f"+{t:g}" for t in TARGET.plus]
    for col, plc in enumerate(places):
        for r, (metric, label) in enumerate(rows):
            ax = axes[r][col]
            for fam, g in iso[iso["place"] == plc].groupby("family"):
                pts = []
                for i, x in enumerate(xs):
                    h = g[g["target"] == x]
                    if h["prompt_id"].nunique() >= min_prompts:
                        pts.append((i, *bootstrap_ci(h[metric], groups=h["prompt_id"])))
                if pts:
                    i, m, lo, hi = (np.array(v) for v in zip(*pts))
                    ax.errorbar(i, m, yerr=[m - lo, hi - m], marker="o", capsize=3, label=fam)
            ax.set_xticks(range(len(xs)), xs)
            ax.set_xlabel(f"added {TARGET.label}")
            ax.set_ylabel(label)
            if r == 0:
                ax.set_title(plc)
            if ax.get_legend_handles_labels()[0]:
                ax.legend(fontsize=7)
    fig.suptitle(f"Matched motion: artifacts and scene change (points with at least {min_prompts} prompts)")
    fig.savefig(paths.figures / "iso_motion.png", dpi=150)
    plt.close(fig)


def plot_preservation(df: pd.DataFrame, paths: Paths) -> None:
    col = f"d_{TARGET.col}"
    d = df[df["kind"] != "base"].dropna(subset=["lpips_mean", col])
    if d.empty:
        return
    fig, ax = plt.subplots(figsize=(8, 5), constrained_layout=True)
    for fam, g in d.groupby("family"):
        ax.scatter(g[col], g["lpips_mean"], s=10, alpha=0.5, label=fam)
    ax.set_xlabel(f"change vs unsteered: {TARGET.label}")
    ax.set_ylabel("LPIPS vs unsteered (higher = scene changed more)")
    ax.legend()
    fig.savefig(paths.figures / "preservation.png", dpi=150)
    plt.close(fig)


def write_summary(df: pd.DataFrame, paths: Paths) -> None:
    lines = [f"# Summary: {paths.sweep.name}", "", f"{len(df)} videos.", ""]
    s = df[df["kind"] == "steer"]
    d = f"d_{TARGET.col}"
    if not s.empty:
        g = (s.groupby(["family", "layers", "window", "alpha"])
             .agg(n=("key", "size"), **{d: (d, "mean")}, d_warp=("d_warp_err", "mean"),
                  lpips=("lpips_mean", "mean"), clip=("clip", "mean"))
             .reset_index())
        g["abs_change"] = g[d].abs()
        top = g.sort_values("abs_change", ascending=False).head(15).drop(columns="abs_change")
        lines += [f"## Largest changes in {TARGET.col}", "", top.to_markdown(index=False, floatfmt=".3f"), ""]
        g.to_csv(paths.figures / "conditions.csv", index=False)
    lines += ["## Per family (mean and 95% bootstrap interval)", "",
              f"| family | n | change in {TARGET.col} | warping error | LPIPS vs unsteered | CLIP |",
              "|---|---|---|---|---|---|"]
    for fam, g in df.groupby("family"):
        cells = [_ci_cell(g[col], g["prompt_id"]) for col in (d, "warp_err", "lpips_mean", "clip")]
        lines.append(f"| {fam} | {len(g)} | " + " | ".join(cells) + " |")
    lines += ["", *iso_tables(df), *robustness_table(df)]
    (paths.figures / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    cfg = load_config(args.config)
    global TARGET
    TARGET = target_for(cfg)
    paths = Paths(cfg)
    paths.figures.mkdir(parents=True, exist_ok=True)
    plot_quality_map(paths)
    if any(paths.sweep.glob("results*.csv")):
        df = load_results(paths)
        plot_screen(df, paths)
        plot_steps(df, paths)
        plot_dose(df, paths)
        plot_iso(df, paths)
        plot_preservation(df, paths)
        write_summary(df, paths)
    print(f"figures and summary in {paths.figures}")


if __name__ == "__main__":
    main()
