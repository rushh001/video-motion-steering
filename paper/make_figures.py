"""Every figure and number in the paper, from the merged result tables. Runs on the laptop (no GPU).

    python paper/make_figures.py            # reads results/combined/vms_out, writes paper/figures and paper/numbers.json

  fig_where_when   (a) where the speed direction is readable, (b) where adding it changes speed, (c) the step map
  fig_matched      steering minus prompt edit at the prompt edit's own speed (LPIPS), in four settings
  fig_cap          broken videos vs strength, plain addition vs range-capped
  fig_pan          camera pan at -alpha vs +alpha for the three pan vectors, and the direction test in five settings
  fig_both         steering the prompt pass only vs both guidance passes
  numbers.json     the numbers quoted in the text and tables, so the text can be checked against the data

Intervals are 95% bootstrap intervals over prompts (seeds of one prompt are averaged first), as in steer.analyze.
"""
from __future__ import annotations

import json
import os
import sys
from math import comb
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("VMS_OUTPUT", str(ROOT / "results" / "combined" / "vms_out"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from steer import analyze  # noqa: E402
from steer.analyze import BROKEN_DINO, BROKEN_WARP_RATIO, bootstrap_ci, load_results, prompt_matched  # noqa: E402
from steer.data import Paths, load_config, output_root  # noqa: E402

OUT = ROOT / "paper" / "figures"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"   # categorical slots 1-3 (pass the colour-blind checks as a set)
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
SEQ = LinearSegmentedColormap.from_list("seq_blue", ["#ffffff", "#cce3fd", "#84b9f3", "#257de0", "#0f4a96"])
NUMBERS: dict = {}

plt.rcParams.update({
    "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "legend.fontsize": 7.5, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 0.6, "grid.color": GRID, "grid.linewidth": 0.6, "lines.linewidth": 1.6,
    "figure.dpi": 150, "savefig.bbox": "tight", "savefig.pad_inches": 0.03, "pdf.fonttype": 42,
})


def results(name: str) -> pd.DataFrame:
    return load_results(Paths(load_config(ROOT / "configs" / f"{name}.yaml")))


def save(fig, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(OUT / f"{name}.png", dpi=220)
    plt.close(fig)
    print(f"wrote {name}")


def sign_p(k: int, n: int) -> float:
    """Two-sided sign test."""
    t = min(k, n - k)
    return min(1.0, 2 * sum(comb(n, i) for i in range(t + 1)) / 2 ** n)


def broken(df: pd.DataFrame) -> pd.Series:
    return (df["dino_cos"] < BROKEN_DINO) | (df["warp_err"] > BROKEN_WARP_RATIO * df["warp_err_base"])


# --- Figure: where and when -------------------------------------------------------------------------------------

def fig_where_when() -> None:
    vec = torch.load(output_root() / "vectors_speed.pt", map_location="cpu", weights_only=False)
    acc = vec["heldout_pair_acc"].numpy()                       # (steps, blocks)
    scr = results("screening")
    scr = scr[(scr["kind"] == "steer") & (scr["alpha"] == 1.0) & (scr["window"] != "0.0-1.0")]
    windows = ["0.0-0.1", "0.1-0.3", "0.3-0.6", "0.6-1.0"]
    groups = sorted(scr["layers"].unique())
    grid = scr.groupby(["layers", "window"])["d_motion"].mean().unstack()[windows].loc[groups]
    sm = results("stepmap")
    sm = sm[sm["kind"] == "steer"]

    fig, ax = plt.subplots(1, 3, figsize=(7.0, 2.3), gridspec_kw={"width_ratios": [1.3, 0.85, 1.25], "wspace": 0.72})
    im = ax[0].imshow(acc.T, origin="lower", aspect="auto", cmap=SEQ, vmin=0.5, vmax=1.0)
    ax[0].set(xlabel="denoising step (of 20)", ylabel="block (of 30)", title="(a) Readable: pair accuracy")
    ax[0].set_xticks([0, 5, 10, 15, 19]); ax[0].set_yticks([0, 5, 10, 15, 20, 25, 29])
    cb = fig.colorbar(im, ax=ax[0], fraction=0.05, pad=0.03, ticks=[0.5, 0.75, 1.0])
    cb.outline.set_visible(False)

    im = ax[1].imshow(grid.to_numpy(), origin="lower", aspect="auto", cmap=SEQ, vmin=0)
    for i in range(grid.shape[0]):
        for j in range(grid.shape[1]):
            v = grid.iat[i, j]
            ax[1].text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=7,
                       color="white" if v > 0.6 * np.nanmax(grid.to_numpy()) else INK)
    ax[1].set_xticks(range(4), ["0–10%", "10–30%", "30–60%", "60–100%"], rotation=30, ha="right")
    ax[1].set_yticks(range(len(groups)), [g[1:].replace("-", "–") for g in groups])
    ax[1].set(xlabel="steps steered", title="(b) Steerable: Δmotion, α = 1")
    ax[1].set_ylabel("blocks", labelpad=1)

    wins = sorted(sm["window"].unique(), key=lambda w: float(w.split("-")[0]))
    x = np.arange(len(wins))
    for k, (alpha, colour) in enumerate([(1.0, BLUE), (2.0, ORANGE)]):
        stats = [bootstrap_ci(g["d_motion"], groups=g["prompt_id"])
                 for g in (sm[(sm["alpha"] == alpha) & (sm["window"] == w)] for w in wins)]
        m, lo, hi = (np.array(v) for v in zip(*stats))
        ax[2].bar(x + (k - 0.5) * 0.4, m, 0.36, color=colour, label=f"α = {alpha:g}")
        ax[2].errorbar(x + (k - 0.5) * 0.4, m, [m - lo, hi - m], fmt="none", ecolor=INK, elinewidth=0.6)
        NUMBERS.setdefault("stepmap", {})[f"alpha{alpha:g}"] = {w: [round(a, 2), round(b, 2), round(c, 2)]
                                                                for w, a, b, c in zip(wins, m, lo, hi)}
    ax[2].set_xticks(x, [f"{int(round(float(w.split('-')[0]) * 20))}–{int(round(float(w.split('-')[1]) * 20)) - 1}"
                         for w in wins], rotation=45, ha="right")
    ax[2].set(xlabel="steps steered (two at a time)", ylabel="Δmotion (% width / frame)",
              title="(c) When: the step map")
    ax[2].yaxis.grid(True); ax[2].set_axisbelow(True)
    ax[2].legend(frameon=False, loc="upper right")
    save(fig, "fig_where_when")
    NUMBERS["readable_best"] = {"acc_ge_0.95_sites": int((acc >= 0.95).sum()),
                                "screening_dmotion_alpha1": {g: {w: round(float(grid.loc[g, w]), 2) for w in windows}
                                                             for g in groups}}
    full = results("screening"); full = full[full["kind"] == "steer"]
    per = full.groupby(["seed", "layers", "window", "alpha"])["d_motion"].mean().unstack("seed").dropna()
    NUMBERS["screening_seed_r"] = {"pearson": round(float(per[0].corr(per[1])), 3),
                                   "spearman": round(float(per[0].rank().corr(per[1].rank())), 3), "n": len(per)}


# --- Figure: steering vs the prompt edit at matched speed -------------------------------------------------------

SETTINGS = [("confirm", "Template prompts, 17 frames"), ("long33", "Template prompts, 33 frames"),
            ("speed_free", "VBench prompts, 17 frames"), ("long81_speed", "Template prompts, 81 frames")]
PLACES = [("b15-19 w0.1-0.3", "steps 10–30%"), ("b15-19 w0.0-1.0", "all steps")]


def fig_matched() -> None:
    analyze.TARGET = analyze.Target()
    rows = []
    for name, label in SETTINGS:
        df = results(name)
        pm = prompt_matched(df)
        pm = pm[pm["family"] == "add"]
        edits = df[df["kind"].isin(["prompt_pos", "prompt_neg"])]
        for kind, sgn in [("prompt_pos", 1), ("prompt_neg", -1)]:
            e = edits[edits["kind"] == kind]
            NUMBERS.setdefault("prompt_edit_worked", {}).setdefault(name, {})[kind] = \
                f"{int((sgn * e['d_motion'] > 0).sum())}/{len(e)}"
        for edit in ("prompt_pos", "prompt_neg"):
            for plc, plabel in PLACES:
                g = pm[(pm["edit"] == edit) & (pm["place"] == plc)]
                n = g["prompt_id"].nunique()
                if n < 3:
                    continue
                r = {"setting": label, "name": name, "edit": edit, "place": plabel, "n": n}
                for metric in ("lpips_mean", "dino_cos", "warp_err", "clip"):
                    r[metric] = [round(v, 4) for v in bootstrap_ci(g[metric], groups=g["prompt_id"])]
                rows.append(r)
    NUMBERS["matched"] = rows

    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.4), sharex=True, gridspec_kw={"wspace": 0.08})
    for a, (edit, title) in zip(ax, [("prompt_pos", "vs “very fast”"), ("prompt_neg", "vs “very slowly”")]):
        ticks = []
        for i, (_, label) in enumerate(SETTINGS):
            ticks.append((-2.6 * i - 0.5, label))
            for k, (plabel, colour) in enumerate([("steps 10–30%", BLUE), ("all steps", ORANGE)]):
                y = -2.6 * i - k
                r = [x for x in rows if x["setting"] == label and x["edit"] == edit and x["place"] == plabel]
                if not r:
                    a.text(-0.2, y, "too few prompts reached the edit's speed" if k == 0 else "", va="center",
                           ha="center", fontsize=6.5, color=MUTED)
                    continue
                m, lo, hi = r[0]["lpips_mean"]
                a.errorbar(m, y, xerr=[[m - lo], [hi - m]], fmt="o", ms=4.5, color=colour, ecolor=colour,
                           elinewidth=1.4, mec="white", mew=0.6)
                a.text(0.012, y, f"n = {r[0]['n']}", va="center", fontsize=6.5, color=MUTED)
        a.axvline(0, color=MUTED, lw=0.8)
        a.set_title(title)
        a.xaxis.grid(True); a.set_axisbelow(True)
        a.set_yticks([t[0] for t in ticks], [t[1] for t in ticks] if a is ax[0] else [""] * len(ticks))
        a.tick_params(axis="y", length=0)
        a.spines["left"].set_visible(False)
        a.set_xlim(-0.42, 0.07); a.set_ylim(-9.4, 0.6)
    fig.supxlabel("ΔLPIPS, steering − prompt edit, at the prompt edit's own speed (below 0: steering keeps the scene better)",
                  fontsize=8, y=-0.06)
    ax[1].plot([], [], "o", color=BLUE, label="steered on steps 10–30%")
    ax[1].plot([], [], "o", color=ORANGE, label="steered on all steps")
    fig.legend(*ax[1].get_legend_handles_labels(), frameon=False, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.09),
               handletextpad=0.2)
    save(fig, "fig_matched")


# --- Figure: capping ---------------------------------------------------------------------------------------------

def fig_cap() -> None:
    df = results("confirm")
    s = df[(df["kind"] == "steer") & df["family"].isin(["add", "cap"]) & (df["alpha"] > 0)].copy()
    s["broken"] = broken(s)
    fig, ax = plt.subplots(1, 2, figsize=(4.6, 2.0), sharey=True, gridspec_kw={"wspace": 0.1})
    for a, (plc, title) in zip(ax, PLACES):
        for fam, colour, name in [("add", ORANGE, "addition"), ("cap", BLUE, "range-capped")]:
            g = s[(s["place"] == plc) & (s["family"] == fam)]
            stats = {al: bootstrap_ci(h["broken"].astype(float), groups=h["prompt_id"]) for al, h in g.groupby("alpha")}
            al = sorted(stats)
            m, lo, hi = (100 * np.array([stats[k][i] for k in al]) for i in range(3))
            xs = np.arange(len(al))
            a.fill_between(xs, lo, hi, color=colour, alpha=0.15, lw=0)
            a.plot(xs, m, "-o", color=colour, ms=4, mec="white", mew=0.6)
            a.text(xs[-1] + 0.12, m[-1], name, color=INK, va="center", fontsize=7)
            NUMBERS.setdefault("cap_broken_pct", {}).setdefault(title, {})[fam] = {
                f"{k:g}": [round(float(v), 1) for v in (m[i], lo[i], hi[i])] for i, k in enumerate(al)}
        a.set_xticks(np.arange(len(al)), [f"{k:g}" for k in al])
        a.set_xlim(-0.2, len(al) + 0.9)
        a.set(title=f"steered on {title}", xlabel="strength α")
        a.yaxis.grid(True); a.set_axisbelow(True)
    ax[0].set_ylabel("broken videos (%)")
    save(fig, "fig_cap")


# --- Figure: pan -------------------------------------------------------------------------------------------------

def pan_pairs(df: pd.DataFrame, layers: str, alpha: float) -> pd.DataFrame:
    s = df[(df["kind"] == "steer") & (df["layers"] == layers) & (df["alpha"].abs() == alpha)].copy()
    s["intact"] = ~broken(s)
    pos = s[s["alpha"] > 0].set_index(["prompt_id", "seed"])
    neg = s[s["alpha"] < 0].set_index(["prompt_id", "seed"])
    return pos[["cam_dx", "intact", "d_motion"]].join(neg[["cam_dx", "intact", "d_motion"]], lsuffix="_p", rsuffix="_n",
                                                      how="inner")


def pan_stats(j: pd.DataFrame) -> dict:
    diff = j["cam_dx_p"] - j["cam_dx_n"]
    k, n = int((diff > 0).sum()), len(diff)
    scenes = diff.groupby(level=0).mean()
    return {"pairs": f"{k}/{n}", "k": k, "n": n, "p": sign_p(k, n), "scenes": f"{int((scenes > 0).sum())}/{len(scenes)}",
            "median_diff": round(float(diff.median()), 3),
            "intact_pct": round(100 * float(pd.concat([j["intact_p"], j["intact_n"]]).mean()), 1)}


def fig_pan() -> None:
    vecs = [("pan_reg_confirm", "Outcome: regression", 1.0), ("pan_confirm", "Outcome: difference", 1.0),
            ("pan_promptvec_confirm", "Prompt contrast", 6.0)]
    fig, ax = plt.subplots(1, 4, figsize=(7.0, 1.9), gridspec_kw={"width_ratios": [1, 1, 1, 1.5], "wspace": 0.5})
    lim = 2.6
    for a, (name, title, alpha) in zip(ax, vecs):
        j = pan_pairs(results(name), "b15-19", alpha)
        st = pan_stats(j)
        NUMBERS.setdefault("pan_vectors", {})[name] = {f"alpha{alpha:g}": st}
        a.plot([-lim, lim], [-lim, lim], color=MUTED, lw=0.8)
        a.scatter(j["cam_dx_n"].clip(-lim, lim), j["cam_dx_p"].clip(-lim, lim), s=11, color=BLUE, edgecolor="white",
                  linewidth=0.4, zorder=3)
        a.set(xlim=(-lim, lim), ylim=(-lim, lim), title=title, xlabel="pan at −α")
        a.set_aspect("equal")
        a.text(0.04, 0.97, f"+α > −α in\n{st['pairs']} pairs", transform=a.transAxes, va="top", fontsize=7)
    ax[0].set_ylabel("pan at +α (% width / frame)")

    settings = [("pan_reg_confirm", "b15-19", "1.3B, 17 frames, pan prompts"),
                ("w14b_pan", "b20-24", "14B, 17 frames, pan prompts"),
                ("pan_free", "b15-19", "1.3B, 17 frames, VBench scenes"),
                ("long81_pan", "b15-19", "1.3B, 81 frames, pan prompts")]
    a = ax[3]
    for i, (name, layers, label) in enumerate(settings):
        df = results(name)
        for alpha, colour, dy in [(0.5, BLUE, 0.14), (1.0, ORANGE, -0.14)]:
            st = pan_stats(pan_pairs(df, layers, alpha))
            NUMBERS.setdefault("pan_settings", {}).setdefault(name, {})[f"alpha{alpha:g}"] = st
            frac = 100 * st["k"] / st["n"]
            a.plot([50, frac], [-i + dy] * 2, color=colour, lw=1.4)
            a.plot(frac, -i + dy, "o", color=colour, ms=4.5, mec="white", mew=0.6)
            a.text(frac + 2, -i + dy, st["pairs"], va="center", fontsize=6.5, color=MUTED)
        e = df[df["kind"].isin(["prompt_pos", "prompt_neg"])]
        ok = int(((e["kind"] == "prompt_pos") & (e["d_cam_dx"] > 0)).sum() + ((e["kind"] == "prompt_neg") & (e["d_cam_dx"] < 0)).sum())
        NUMBERS["pan_settings"][name]["prompt_edit_intended"] = f"{ok}/{len(e)}"
        a.plot(100 * ok / len(e), -i, "D", color=AQUA, ms=4, mec="white", mew=0.6)
        a.text(2, -i + 0.43, label, fontsize=6.5, color=INK, va="center")
    a.axvline(50, color=MUTED, lw=0.8)
    a.set(xlim=(0, 118), ylim=(-len(settings) + 0.5, 0.75), xlabel="videos moved the intended way (%)",
          title="Direction test, four settings")
    a.set_yticks([]); a.spines["left"].set_visible(False)
    a.set_xticks([0, 50, 100])
    a.plot([], [], "o", color=BLUE, label="steer, α 0.5"); a.plot([], [], "o", color=ORANGE, label="steer, α 1")
    a.plot([], [], "D", color=AQUA, label="prompt edit")
    a.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.36), fontsize=6.5, handletextpad=0.1, ncol=3,
             columnspacing=0.8)
    save(fig, "fig_pan")

    # side effect on total motion (regression vs group difference vs prompt contrast), all three block groups
    for name, _, alpha in vecs:
        s = results(name); s = s[s["kind"] == "steer"]
        NUMBERS.setdefault("pan_side_effect", {})[name] = {
            f"{sg}{alpha:g}": {"median_dmotion": round(float(g["d_motion"].median()), 2),
                               "more_motion": f"{int((g['d_motion'] > 0).sum())}/{len(g)}",
                               "median_dcam": round(float(g["d_cam_dx"].median()), 2)}
            for sg, g in [("-", s[s["alpha"] == -alpha]), ("+", s[s["alpha"] == alpha])]}


# --- Figure: both guidance passes --------------------------------------------------------------------------------

def fig_both() -> None:
    both, cond = results("confirm_both"), results("confirm")
    key = ["prompt_id", "seed", "place", "alpha"]
    b = both[both["kind"] == "steer"].assign(broken=lambda d: broken(d)).set_index(key)
    c = cond[(cond["kind"] == "steer") & (cond["family"] == "add")].assign(broken=lambda d: broken(d)).set_index(key)
    j = b[["d_motion", "lpips_mean", "broken"]].join(c[["d_motion", "lpips_mean", "broken"]], lsuffix="_both",
                                                     rsuffix="_cond", how="inner").reset_index()
    fig, ax = plt.subplots(1, 2, figsize=(4.6, 2.0), sharey=True, gridspec_kw={"wspace": 0.1})
    for a, (plc, title) in zip(ax, PLACES):
        g = j[(j["place"] == plc) & (j["alpha"] > 0)]
        al = sorted(g["alpha"].unique())
        for col, colour, name in [("d_motion_cond", ORANGE, "prompt pass only"), ("d_motion_both", BLUE, "both passes")]:
            med = [g[g["alpha"] == k][col].median() for k in al]
            a.plot(range(len(al)), med, "-o", color=colour, ms=4, mec="white", mew=0.6)
            a.text(len(al) - 0.88, med[-1], name, va="center", fontsize=7)
            NUMBERS.setdefault("both_passes", {}).setdefault(title, {})[col] = {f"{k:g}": round(float(m), 2)
                                                                                for k, m in zip(al, med)}
        a.set_yscale("symlog", linthresh=0.1)
        a.set_xticks(range(len(al)), [f"{k:g}" for k in al]); a.set_xlim(-0.2, len(al) + 1.9)
        a.set(title=f"steered on {title}", xlabel="strength α")
        a.yaxis.grid(True); a.set_axisbelow(True)
    ax[0].set_ylabel("median Δmotion (log scale)")
    save(fig, "fig_both")


# --- Figure: the second model family, CogVideoX-2B -----------------------------------------------------------------

def fig_cogx(screen: str = "cogx_screening", confirm: str = "cogx_confirm", name: str = "fig_cogx",
             map_alpha: float = 0.25) -> None:
    """(a) where and when, as the median motion ratio to the unsteered video (its unsteered clips move from 0.3 to 12,
    so a mean difference is one scene's); (b) steering against the prompt edit at matched speed; (c) the cap."""
    analyze.TARGET = analyze.Target()
    scr = results(screen)
    st = scr[scr["kind"] == "steer"].copy()
    st["ratio"] = st["motion"] / st["motion_base"]
    windows = ["0.0-0.1", "0.1-0.3", "0.3-0.6", "0.6-1.0"]
    groups = sorted(st["layers"].unique())
    grid = st[st["alpha"] == map_alpha].groupby(["layers", "window"])["ratio"].median().unstack()[windows].loc[groups]
    num = NUMBERS.setdefault("cogx", {})
    num["map_n_prompts"] = int(st["prompt_id"].nunique())
    num["map_videos"] = int(len(scr))
    for alpha, g in st.groupby("alpha"):
        t = g.groupby(["layers", "window"])["ratio"].median().unstack()
        num.setdefault("map_median_ratio", {})[f"{alpha:g}"] = {r: {w: round(float(t.loc[r, w]), 2) for w in t.columns}
                                                               for r in t.index}
        bw = g.groupby("window")["ratio"].median()
        num.setdefault("ratio_by_window", {})[f"{alpha:g}"] = {w: round(float(v), 2) for w, v in bw.items()}
        s = g.assign(broken=broken(g)).groupby("window")["broken"].mean()
        num.setdefault("broken_by_window", {})[f"{alpha:g}"] = {w: round(float(v), 2) for w, v in s.items()}
    pair = st[st["alpha"].isin([-map_alpha, map_alpha])].pivot_table(index=["layers", "window", "prompt_id", "seed"],
                                                                      columns="alpha", values="motion").dropna()
    up = (pair[map_alpha] > pair[-map_alpha]).groupby(level=["layers", "window"]).agg(["sum", "size"])
    num["plus_faster_than_minus"] = {"cells": len(up), "cells_all_scenes": int((up["sum"] == up["size"]).sum()),
                                     "scenes": int(up["sum"].sum()), "of": int(up["size"].sum())}

    df = results(confirm)
    edits = df[df["kind"].isin(["prompt_pos", "prompt_neg"])]
    for kind, sgn in [("prompt_pos", 1), ("prompt_neg", -1)]:
        e = edits[edits["kind"] == kind]
        num.setdefault("prompt_edit_worked", {})[kind] = f"{int((sgn * e['d_motion'] > 0).sum())}/{len(e)}"
    s = df[df["kind"] == "steer"].copy()
    s["broken"] = broken(s)
    for (plc, fam, alpha), g in s.groupby(["place", "family", "alpha"]):
        r = num.setdefault("steer", {}).setdefault(plc, {}).setdefault(fam, {})
        r[f"{alpha:g}"] = {"intended": f"{int((np.sign(alpha) * g['d_motion'] > 0).sum())}/{len(g)}",
                           "median_ratio": round(float((g["motion"] / g["motion_base"]).median()), 2),
                           "dino": round(float(g["dino_cos"].mean()), 2),
                           "broken_pct": [round(100 * float(v), 1)
                                          for v in bootstrap_ci(g["broken"].astype(float), groups=g["prompt_id"])]}
    pm = prompt_matched(df)
    rows = []
    for fam in sorted(pm["family"].unique()) if len(pm) else []:
        for edit in ("prompt_pos", "prompt_neg"):
            for plc, plabel in PLACES:
                g = pm[(pm["family"] == fam) & (pm["edit"] == edit) & (pm["place"] == plc)]
                n = g["prompt_id"].nunique()
                if n < 3:
                    continue
                r = {"family": fam, "edit": edit, "place": plabel, "n": n}
                for metric in ("lpips_mean", "dino_cos", "warp_err", "clip"):
                    r[metric] = [round(v, 4) for v in bootstrap_ci(g[metric], groups=g["prompt_id"])]
                rows.append(r)
    num["matched"] = rows

    fig = plt.figure(figsize=(7.0, 2.1))   # explicit boxes: (b) needs room for its row names, (c) is a pair
    ax = [fig.add_axes([x, 0.30, w, 0.58]) for x, w in [(0.065, 0.20), (0.40, 0.185), (0.665, 0.15), (0.84, 0.15)]]
    a = ax[0]
    a.imshow(np.log2(grid.to_numpy()), origin="lower", aspect="auto", cmap=SEQ, vmin=0)
    top = np.nanmax(np.log2(grid.to_numpy()))
    for i in range(grid.shape[0]):
        for j in range(grid.shape[1]):
            v = grid.iat[i, j]
            a.text(j, i, f"{v:.1f}×", ha="center", va="center", fontsize=6.5, color="white" if np.log2(v) > 0.6 * top else INK)
    a.set_xticks(range(4), ["0–10%", "10–30%", "30–60%", "60–100%"], rotation=30, ha="right")
    a.set_yticks(range(len(groups)), [g[1:].replace("-", "–") for g in groups])
    a.set_xlabel("steps steered")
    a.set_ylabel("blocks", labelpad=1)
    a.set_title(f"(a) Motion ratio, α = {map_alpha:g}", loc="left")

    # (b): one colour, rows named on the axis (in (c) the two colours are the two methods)
    a = ax[1]
    ys, labels = [], []
    for i, edit in enumerate(["prompt_pos", "prompt_neg"]):
        for k, plabel in enumerate(["steps 10–30%", "all steps"]):
            y = -1.75 * i - 0.6 * k
            ys.append(y); labels.append(plabel)
            r = [x for x in rows if x["family"] == "add" and x["edit"] == edit and x["place"] == plabel]
            if not r:
                a.text(0, y, "too few matched ", va="center", ha="right", fontsize=6.5, color=MUTED)
                continue
            m, lo, hi = r[0]["lpips_mean"]
            a.errorbar(m, y, xerr=[[m - lo], [hi - m]], fmt="o", ms=4.5, color=BLUE, ecolor=BLUE, elinewidth=1.4,
                       mec="white", mew=0.6)
            a.annotate(f"n = {r[0]['n']}", (max(hi, 0), y), xytext=(5, 0), textcoords="offset points", va="center",
                       fontsize=6.5, color=MUTED)
        a.text(0.0, -1.75 * i + 0.5, "against “very fast”" if edit == "prompt_pos" else "against “very slowly”",
               transform=a.get_yaxis_transform(), va="center", ha="left", fontsize=7.5, color=INK)
    a.axvline(0, color=MUTED, lw=0.8)
    a.set_yticks(ys, labels)
    a.tick_params(axis="y", length=0)
    a.spines["left"].set_visible(False)
    a.set_ylim(-2.85, 0.95)
    lo_all = min([x["lpips_mean"][1] for x in rows if x["family"] == "add"] + [-0.1])
    hi_all = max([x["lpips_mean"][2] for x in rows if x["family"] == "add"] + [0.0])
    a.set_xlim(lo_all - 0.03, hi_all + 0.1)
    a.xaxis.grid(True); a.set_axisbelow(True)
    a.set_xlabel("ΔLPIPS, steering − prompt edit")
    a.set_title("(b) Scene change at matched speed", loc="left", x=-0.52)

    pos = s[(s["alpha"] > 0) & s["family"].isin(["add", "cap"])]
    for a, (plc, title) in zip(ax[2:], PLACES):
        for fam, colour, label in [("add", ORANGE, "addition"), ("cap", BLUE, "range-capped")]:
            g = pos[(pos["place"] == plc) & (pos["family"] == fam)]
            stats = {al: bootstrap_ci(h["broken"].astype(float), groups=h["prompt_id"]) for al, h in g.groupby("alpha")}
            if not stats:
                continue
            al = sorted(stats)
            m, lo, hi = (100 * np.array([stats[k][i] for k in al]) for i in range(3))
            xs = np.arange(len(al))
            a.fill_between(xs, lo, hi, color=colour, alpha=0.15, lw=0)
            a.plot(xs, m, "-o", color=colour, ms=3.5, mec="white", mew=0.6, label=label)
            a.set_xticks(xs, [f"{k:g}" for k in al])
        a.set(xlabel=f"strength α\n({title})", ylim=(-4, 104))
        a.yaxis.grid(True); a.set_axisbelow(True)
    ax[2].set_title("(c) Broken videos (%)", loc="left")
    ax[3].set_yticklabels([])
    ax[2].legend(frameon=False, loc="upper left", handlelength=1.2, borderpad=0.1, borderaxespad=0.2)
    save(fig, name)


def main() -> None:
    for f in (fig_where_when, fig_matched, fig_cap, fig_pan, fig_both, fig_cogx):
        f()
    (ROOT / "paper" / "numbers.json").write_text(json.dumps(NUMBERS, indent=1, default=float) + "\n", encoding="utf-8")
    print("wrote numbers.json")


if __name__ == "__main__":
    main()
