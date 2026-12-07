"""E7: VBench scores in the confirmation comparisons. Joins the per-video scores from steer.vbench_eval
(vms_out/vbench/<sweep name>_*.csv) to the sweep results by key, then repeats analyze's matched comparisons with them:
steering vs the prompt edit at the prompt's own speed (H3), cap and shared vector vs add at matched motion (H2, E4),
and every method at the same strength. Writes figures/<name>/vbench_summary.md.

    python -m steer.vbench_report --config configs/confirm.yaml
"""
from __future__ import annotations

import argparse

import pandas as pd

from . import analyze as A
from .data import Paths, load_config, output_root
from .vbench_eval import DIMENSIONS

SHORT = {"subject_consistency": "subject cons.", "background_consistency": "background cons.",
         "motion_smoothness": "smoothness", "dynamic_degree": "dynamic", "aesthetic_quality": "aesthetic",
         "imaging_quality": "imaging"}


def load_scores(name: str) -> pd.DataFrame:
    files = sorted((output_root() / "vbench").glob(f"{name}_*.csv"))
    if not files:
        raise FileNotFoundError(f"no VBench scores {name}_*.csv in {output_root() / 'vbench'}")
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True).drop_duplicates("key")


def table(rows, keys, groups, label) -> list[str]:
    """Markdown table: one row per group, one 'mean [95% interval]' cell per VBench dimension."""
    head = "| " + " | ".join(keys) + " | n | " + " | ".join(SHORT[d] for d in DIMENSIONS) + " |"
    lines = [label, "", head, "|" + "---|" * (len(keys) + 1 + len(DIMENSIONS))]
    for k, g in rows.groupby(groups):
        k = k if isinstance(k, tuple) else (k,)
        cells = [A._ci_cell(g[d], g["prompt_id"]) for d in DIMENSIONS]
        lines.append("| " + " | ".join(map(str, k)) + f" | {g['prompt_id'].nunique()} | " + " | ".join(cells) + " |")
    return lines + [""]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    cfg = load_config(args.config)
    paths = Paths(cfg)
    A.TARGET = A.target_for(cfg)
    df = A.load_results(paths)
    scores = load_scores(cfg["name"])
    df = df.merge(scores, on="key", how="inner")
    A.ISO_METRICS = tuple(A.ISO_METRICS) + tuple(DIMENSIONS)  # so the matched comparisons carry VBench too

    out = [f"# VBench: {cfg['name']}", "",
           f"{len(df)} videos with VBench scores (custom input mode; no prompt needed). Intervals are over prompts.",
           "Higher is better for every dimension except dynamic degree, which only says whether the video moves.", ""]
    s = df[df["kind"] != "steer"]
    out += table(s, ["kind"], "kind", "## Unsteered and prompt edits")
    st = df[(df["kind"] == "steer") & (df["alpha"] > 0)]
    out += table(st, ["place", "alpha", "family"], ["place", "alpha", "family"], "## Same strength")

    pm = A.prompt_matched(df)
    out += table(pm, ["edit", "place", "family"], ["edit", "place", "family"],
                 "## Steering minus the prompt edit, at the prompt's own speed (H3); positive = steering scores higher")
    iso = A.matched_motion(df)
    key = ["prompt_id", "seed", "place", "target"]
    ref = iso[iso["family"] == "add"]
    for fam in [f for f in iso["family"].unique() if f != "add"]:
        j = iso[iso["family"] == fam].merge(ref, on=key, suffixes=("", "_add"))
        for d in DIMENSIONS:
            j[d] = j[d] - j[f"{d}_add"]
        out += table(j, ["place", "target"], ["place", "target"],
                     f"## {fam} minus add at matched motion; positive = {fam} scores higher")
    dest = output_root() / "figures" / cfg["name"] / "vbench_summary.md"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text("\n".join(out), encoding="utf-8")
    print(f"VBench summary in {dest}")


if __name__ == "__main__":
    main()
