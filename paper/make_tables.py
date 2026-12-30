"""Appendix tables for the paper, built from the analysis summaries (no numbers typed by hand).

    python paper/make_tables.py        # writes paper/tables/*.tex, which main.tex \\input's

Sources: results/combined/vms_out/figures/confirm/summary.md and vbench_summary.md (written by steer.analyze and
steer.vbench_eval from the confirmation sweep: 22 held-out prompts x 2 seeds, blocks 15-19).
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "results" / "combined" / "vms_out" / "figures" / "confirm"
COGX_FIG = ROOT / "results" / "combined" / "vms_out" / "figures" / "cogx_confirm"
COGX_SWEEP = ROOT / "results" / "combined" / "vms_out" / "sweep" / "cogx_confirm"
NUMBERS = Path(__file__).resolve().parent / "numbers.json"
OUT = Path(__file__).resolve().parent / "tables"

PLACE = {"b15-19 w0.0-1.0": "all steps", "b15-19 w0.1-0.3": "steps 10--30\\%"}
EDIT = {"prompt_pos": "``very fast''", "prompt_neg": "``very slowly''"}
KIND = {"base": "unsteered", "prompt_pos": "``very fast'' edit", "prompt_neg": "``very slowly'' edit",
        "text_emb": "text-embedding steering"}


def sections(path: Path) -> dict[str, list[dict[str, str]]]:
    """Every markdown table of a summary file, keyed by the '## ' heading above it."""
    out: dict[str, list[dict[str, str]]] = {}
    head, cols = None, None
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("## "):
            head, cols = line[3:].strip(), None
        elif line.startswith("|") and head is not None:
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            if cols is None:
                cols = cells
            elif not set(cells[0]) <= set("-: "):
                out.setdefault(head, []).append(dict(zip(cols, cells)))
        elif not line.strip():
            continue
        else:
            cols = None if line.startswith("#") else cols
    return out


def section(tables: dict, start: str) -> list[dict[str, str]]:
    hits = [k for k in tables if k.startswith(start)]
    assert len(hits) == 1, (start, hits)
    return tables[hits[0]]


def cell(text: str, digits: int = 3, stack: bool = False) -> str:
    """'0.123 [-0.010, 0.250]' -> value with its interval in small type; bold when the interval excludes 0.

    stack=True puts the interval under the value, for tables with many columns."""
    m = re.fullmatch(r"(-?[\d.]+) \[(-?[\d.]+), (-?[\d.]+)\]", text)
    if not m:
        return text
    v, lo, hi = (float(x) for x in m.groups())
    f = lambda x: f"{x:+.{digits}f}".replace("-", "$-$").replace("+", "$+$")
    val = f"\\textbf{{{f(v)}}}" if (lo > 0 or hi < 0) else f(v)
    rng = f"{{\\scriptsize[{f(lo)}, {f(hi)}]}}"
    return f"\\begin{{tabular}}[c]{{@{{}}c@{{}}}}{val}\\\\[-2pt]{rng}\\end{{tabular}}" if stack else f"{val} {rng}"


def plain(text: str, digits: int = 3) -> str:
    """Like cell() but for absolute values: no sign, no bold."""
    m = re.fullmatch(r"(-?[\d.]+) \[(-?[\d.]+), (-?[\d.]+)\]", text)
    if not m:
        return text
    v, lo, hi = (float(x) for x in m.groups())
    f = lambda x: f"{x:.{digits}f}".replace("-", "$-$")
    return f"{f(v)} {{\\scriptsize[{f(lo)}, {f(hi)}]}}"


def target(t: str) -> str:
    return t.replace("%", "\\%").replace("-", "$-$").replace("+", "$+$")


def write(name: str, spec: str, header: list[str], rows: list[list[str]], breaks: set[int] = frozenset(),
          top: tuple[str, ...] = ()) -> None:
    """top: header lines (complete, with their own \\\\ and rules) placed above `header`."""
    lines = [f"\\begin{{tabular}}{{{spec}}}", "\\toprule", *top, " & ".join(header) + " \\\\", "\\midrule"]
    for i, r in enumerate(rows):
        if i in breaks:
            lines.append("\\midrule")
        lines.append(" & ".join(r) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", ""]
    OUT.mkdir(exist_ok=True)
    (OUT / name).write_text("\n".join(lines), encoding="utf-8")
    print(f"{name}: {len(rows)} rows")


SWEEP = ROOT / "results" / "combined" / "vms_out" / "sweep"
FIGS = ROOT / "results" / "combined" / "vms_out" / "figures"
FRAMES = {"confirm": "17", "long33": "33"}
TD_PLACE = {"b15-19 w0.1-0.3": "10--30\\%", "b15-19 w0.0-1.0": "all"}


def tokendial_tables() -> None:
    """TokenDial's released motion slider on the held-out speed prompts, run in our pipeline (sweeps confirm, 17
    frames, 22 prompts x 2 seeds, and long33, 33 frames, 22 prompts x 1 seed): what each strength does (from the
    results), and the slider against steering at matched motion and against the prompt edits (steer.analyze)."""
    per = {}
    for exp in FRAMES:
        df = pd.concat([pd.read_csv(f) for f in sorted((SWEEP / exp).glob("results*.csv"))], ignore_index=True)
        base = df[df.kind == "base"].drop_duplicates(["prompt_id", "seed"]).set_index(["prompt_id", "seed"])
        td = df[df.kind == "tokendial"]
        b = base.loc[list(zip(td.prompt_id, td.seed))]
        td = td.assign(d=td.motion.to_numpy() - b.motion.to_numpy(), ratio=td.motion.to_numpy() / b.motion.to_numpy(),
                       broken=(td.dino_cos.to_numpy() < 0.5) | (td.warp_err.to_numpy() > 4 * b.warp_err.to_numpy()))
        per[exp] = dict(tuple(td.groupby("alpha")))
        print(f"tokendial {exp}: {len(td)} videos, CLIP {td['clip'].mean():.1f} (unsteered {base['clip'].mean():.1f})")
    alphas = sorted(per["confirm"])
    assert alphas == sorted(per["long33"]) and len(alphas) == 10, alphas

    def stats(g: pd.DataFrame, a: float) -> list[str]:
        way = int((np.sign(a) * g["d"] > 0).sum())
        return [f"{way}/{len(g)}", f"{g['ratio'].median():.2f}", f"{g['broken'].mean():.0%}".replace("%", "\\%"),
                f"{g['lpips_mean'].median():.2f}"]

    write("tokendial_strength.tex", "r" + "cccc" * 2,
          ["strength"] + ["intended", "ratio", "broken", "LPIPS"] * 2,
          [[f"${a:+g}$".replace("+", "{+}")] + stats(per["confirm"][a], a) + stats(per["long33"][a], a) for a in alphas],
          breaks={alphas.index(1.0)},
          top=("& \\multicolumn{4}{c}{17 frames, 44 videos} & \\multicolumn{4}{c}{33 frames, 22 videos} \\\\",
               "\\cmidrule(lr){2-5}\\cmidrule(lr){6-9}"))

    rows, edit_rows = [], []
    for exp, frames in FRAMES.items():
        summ = sections(FIGS / exp / "summary.md")
        # the paired table shares the heading "Matched motion", so its rows carry family = comparison
        pairs = [r for r in section(summ, "Matched motion") if r["family"] == "tokendial \u2212 add"]
        assert len(pairs) == 12, (exp, len(pairs))
        for plc in TD_PLACE:
            for r in [r for r in pairs if r["place"] == plc]:
                rows.append([frames, TD_PLACE[plc], target(r["target"]), r["n"], cell(r["LPIPS"]), cell(r["DINO"]),
                             cell(r["warp_err"])])
        reach = {}
        for r in section(summ, "Matched motion"):
            if r["family"] in ("tokendial", "add") and r["target"] == "+2" and r["place"] in ("tokendial", "b15-19 w0.1-0.3"):
                reach[r["place"]] = r["n"]
        print(f"tokendial {exp}: prompts reaching +2: {reach}")
        h3 = section(summ, "Steering vs the prompt edit")
        for edit in ("prompt_pos", "prompt_neg"):
            for fam, plc, label in [("add", "b15-19 w0.1-0.3", "steering, 10--30\\%"),
                                    ("add", "b15-19 w0.0-1.0", "steering, all"),
                                    ("tokendial", "tokendial", "TokenDial")]:
                r = [x for x in h3 if x["edit"] == edit and x["family"] == fam and x["place"] == plc]
                assert len(r) == 1, (exp, edit, fam, plc, len(r))
                r = r[0]
                edit_rows.append([frames, EDIT[edit], label, r["n"], cell(r["\u0394LPIPS"]), cell(r["\u0394DINO"]),
                                  cell(r["\u0394warp_err"])])
    write("tokendial_matched.tex", "cclrccc",
          ["frames", "steering steps", "target", "$n$", "$\\Delta$LPIPS", "$\\Delta$DINO", "$\\Delta$warp"],
          rows, breaks={6, 12, 18})
    write("tokendial_edit.tex", "cllrccc",
          ["frames", "edit", "method", "$n$", "$\\Delta$LPIPS", "$\\Delta$DINO", "$\\Delta$warp"],
          edit_rows, breaks={3, 6, 9})


def main() -> None:
    summ = sections(FIG / "summary.md")
    vb = sections(FIG / "vbench_summary.md")
    dims = ["subject cons.", "background cons.", "smoothness", "dynamic", "aesthetic", "imaging"]
    dim_head = ["subject", "background", "smooth", "dynamic", "aesthetic", "imaging"]

    # B: one shared vector per block minus per-step vectors, at matched motion
    rows = [r for r in section(summ, "Matched motion") if r["family"].startswith("add-shared") and "add" in r["family"][10:]]
    assert len(rows) == 12, len(rows)
    write("shared.tex", "llrcccc",
          ["steps", "target", "$n$", "$\\Delta$warp", "$\\Delta$LPIPS", "$\\Delta$DINO", "$\\Delta$CLIP"],
          [[PLACE[r["place"]], target(r["target"]), r["n"], cell(r["warp_err"]), cell(r["LPIPS"]), cell(r["DINO"]),
            cell(r["CLIP"], 2)] for r in rows], breaks={6})

    # C1: steering minus the prompt edit at the prompt's own speed, VBench dimensions
    rows = [r for r in section(vb, "Steering minus the prompt edit") if r["family"] in ("add", "cap")]
    assert len(rows) == 8, len(rows)
    write("vbench_prompt.tex", "lllr" + "c" * 6, ["edit", "steps", "method", "$n$"] + dim_head,
          [[EDIT[r["edit"]], PLACE[r["place"]], r["family"], r["n"]]
           + [cell(r[d], 1 if d == "imaging" else 3, stack=True) for d in dims] for r in rows], breaks={4})

    # C2: cap minus add at matched motion, VBench dimensions
    rows = [r for r in section(vb, "cap minus add at matched motion") if r["target"] in ("+1", "+2", "+4")]
    assert len(rows) == 6, len(rows)
    write("vbench_cap.tex", "llr" + "c" * 6, ["steps", "target", "$n$"] + dim_head,
          [[PLACE[r["place"]], target(r["target"]), r["n"]] + [cell(r[d], 1 if d == "imaging" else 3, stack=True) for d in dims]
           for r in rows], breaks={3})

    # D: the text-side baselines next to the unsteered videos
    fam = {r["family"]: r for r in section(summ, "Per family")}
    write("text.tex", "lrcccc", ["", "videos", "change in motion", "warp error", "LPIPS to unsteered", "CLIP"],
          [[KIND[k], fam[k]["n"], cell(fam[k]["change in motion"], 2) if k != "base" else "0",
            plain(fam[k]["warping error"]), plain(fam[k]["LPIPS vs unsteered"]) if k != "base" else "--",
            plain(fam[k]["CLIP"], 1)] for k in ("base", "prompt_pos", "prompt_neg", "text_emb")])
    reach = {r["target"]: r["n"] for r in section(summ, "Matched motion") if r["family"] == "text_emb"}
    print("text_emb prompts reaching each target (of 22):", reach)

    cogx_tables()
    tokendial_tables()


def cogx_tables() -> None:
    """CogVideoX-2B appendix: the screening by step window (numbers.json, from make_figures.py) and the held-out
    confirmation (its result CSVs and steer.analyze's summary)."""
    pct = lambda x: f"{100 * x:.0f}\\%"
    sgn = lambda a: f"{a:+g}".replace("-", "$-$").replace("+", "$+$")

    # E1: screening, by step window (median over 6 block groups x 8 prompts)
    cx = json.loads(NUMBERS.read_text(encoding="utf-8"))["cogx"]
    wins = [("0.0-0.1", "0--10\\%"), ("0.1-0.3", "10--30\\%"), ("0.3-0.6", "30--60\\%"), ("0.6-1.0", "60--100\\%"),
            ("0.0-1.0", "all steps")]
    al = ["-0.25", "0.25", "0.5"]
    write("cogx_map.tex", "lcccccc", ["steps"] + [sgn(float(a)) for a in al] * 2,
          [[lab] + [f"{cx['ratio_by_window'][a][w]:.2f}" for a in al] + [pct(cx["broken_by_window"][a][w]) for a in al]
           for w, lab in wins],
          top=("& \\multicolumn{3}{c}{motion ratio} & \\multicolumn{3}{c}{broken} \\\\",
               "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}"))

    # E2: confirmation, median ratio and broken share at each strength, addition / cap
    df = pd.concat([pd.read_csv(f) for f in sorted(COGX_SWEEP.glob("results*.csv"))], ignore_index=True)
    df = df.drop_duplicates("key")
    base = df[df.kind == "base"].set_index(["prompt_id", "seed"])
    for c in ["motion", "warp_err"]:
        df["b_" + c] = [base.loc[(p, s), c] for p, s in zip(df.prompt_id, df.seed)]
    df["ratio"] = df.motion / df.b_motion
    df["broken"] = (df.dino_cos < 0.5) | (df.warp_err / df.b_warp_err > 4)
    st = df[df.kind == "steer"]
    g = st.groupby(["window", "method", "alpha"]).agg(ratio=("ratio", "median"), broken=("broken", "mean"),
                                                      n=("key", "size"))
    assert (g.n == 44).all(), g.n.unique()
    rows = []
    for a in sorted(st.alpha.unique()):
        r = [sgn(a)]
        for w in ["0.1-0.3", "0.0-1.0"]:
            r += [f"{g.loc[(w, 'add', a), 'ratio']:.2f} / {g.loc[(w, 'cap', a), 'ratio']:.2f}",
                  f"{pct(g.loc[(w, 'add', a), 'broken'])} / {pct(g.loc[(w, 'cap', a), 'broken'])}"]
        rows.append(r)
    write("cogx_steer.tex", "lcccc", ["$\\alpha$", "motion ratio", "broken", "motion ratio", "broken"], rows,
          top=("& \\multicolumn{2}{c}{steps 10--30\\%} & \\multicolumn{2}{c}{all steps} \\\\",
               "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}"))
    for k in ["prompt_pos", "prompt_neg"]:
        e = df[df.kind == k]
        right = int((np.sign(e.motion - e.b_motion) == (1 if k == "prompt_pos" else -1)).sum())
        print(f"cogx {k}: {right}/{len(e)} moved the intended way, median ratio {e.ratio.median():.2f}")

    # E3: steering minus the prompt edit at the prompt's own speed
    summ = sections(COGX_FIG / "summary.md")
    rows = section(summ, "Steering vs the prompt edit")
    order = {"prompt_pos": 0, "prompt_neg": 1, "b15-19 w0.1-0.3": 0, "b15-19 w0.0-1.0": 1, "add": 0, "cap": 1}
    rows = sorted(rows, key=lambda r: (order[r["edit"]], order[r["place"]], order[r["family"]]))
    assert len(rows) == 8, len(rows)
    write("cogx_prompt.tex", "lllrcccc",
          ["edit", "steps", "method", "$n$", "$\\Delta$warp", "$\\Delta$LPIPS", "$\\Delta$DINO", "$\\Delta$CLIP"],
          [[EDIT[r["edit"]], PLACE[r["place"]], r["family"], r["n"], cell(r["Δwarp_err"], stack=True),
            cell(r["ΔLPIPS"], stack=True), cell(r["ΔDINO"], stack=True), cell(r["ΔCLIP"], 2, stack=True)]
           for r in rows], breaks={4})

    # E4: cap minus addition at matched motion
    # the paired table shares the heading, so its rows carry the first table's column names (family = comparison)
    rows = [r for r in section(summ, "Matched motion") if r["family"] == "cap − add"]
    rows = sorted(rows, key=lambda r: order[r["place"]])
    assert len(rows) == 12, len(rows)
    write("cogx_cap.tex", "llrcccc",
          ["steps", "target", "$n$", "$\\Delta$warp", "$\\Delta$LPIPS", "$\\Delta$DINO", "$\\Delta$CLIP"],
          [[PLACE[r["place"]], target(r["target"]), r["n"], cell(r["warp_err"]), cell(r["LPIPS"]), cell(r["DINO"]),
            cell(r["CLIP"], 2)] for r in rows], breaks={6})

    cogx_pan_tables()


def pan_runs(name: str) -> pd.DataFrame:
    """One CogVideoX pan sweep with each video's unsteered pan, warp error and CLIP alongside."""
    folder = ROOT / "results" / "combined" / "vms_out" / "sweep" / name
    df = pd.concat([pd.read_csv(f) for f in sorted(folder.glob("results*.csv"))], ignore_index=True)
    df = df.drop_duplicates("key")
    base = df[df.kind == "base"].set_index(["prompt_id", "seed"])
    for c in ["cam_dx", "warp_err", "clip"]:
        df["b_" + c] = [base.loc[(p, s), c] for p, s in zip(df.prompt_id, df.seed)]
    df["broken"] = (df.dino_cos < 0.5) | (df.warp_err / df.b_warp_err > 4)
    return df


def pan_pairs_at(df: pd.DataFrame, a: float, window: str | None = None) -> pd.DataFrame:
    """Steered videos at +a and -a for the same scene and seed, side by side (suffixes _p and _m)."""
    st = df[df.kind == "steer"]
    if window is not None:
        st = st[st.window == window]
    return st[st.alpha == a].merge(st[st.alpha == -a], on=["prompt_id", "seed"], suffixes=("_p", "_m"))


def sign_p(k: int, n: int) -> float:
    from math import comb
    m = min(k, n - k)
    return min(1.0, 2 * sum(comb(n, i) for i in range(m + 1)) / 2 ** n)


def turned(j: pd.DataFrame) -> int:
    """Videos whose camera went the other way: a clear left pan made a clear right pan at -a, or the reverse at +a."""
    return int(((j.b_cam_dx_m > 0.2) & (j.cam_dx_m < -0.2)).sum() + ((j.b_cam_dx_p < -0.2) & (j.cam_dx_p > 0.2)).sum())


def cogx_pan_tables() -> None:
    """CogVideoX-2B pan: the step-window screening (scenes 2-7, 1 seed) and the held-out test (scenes 8-19 x 2 seeds,
    steps 10-30%), from their result CSVs. Pan is cam_dx, + = pans left."""
    pct = lambda x: f"{100 * x:.0f}\\%"
    num = lambda x: f"{x:.2f}".replace("-", "$-$")

    # E5: screening, by step window
    df = pan_runs("cogx_pan_screening")
    assert len(df) == 162, len(df)
    wins = [("0.0-0.1", "0--10\\%"), ("0.1-0.3", "10--30\\%"), ("0.3-0.6", "30--60\\%"), ("0.6-1.0", "60--100\\%")]
    rows = []
    for w, lab in wins:
        order, shift, broken = [], [], 0
        for a in [1.0, 2.0, 4.0]:
            j = pan_pairs_at(df, a, w)
            assert len(j) == 6, (w, a, len(j))
            d = j.cam_dx_p - j.cam_dx_m
            order.append(f"{int((d > 0).sum())}/6")
            shift.append(num(d.median()))
            if a == 4.0:
                broken = int(j.broken_p.sum() + j.broken_m.sum())
        rows.append([lab] + order + shift + [f"{broken}/12"])
    write("cogx_pan_screen.tex", "lccccccc",
          ["steps", "$\\pm1$", "$\\pm2$", "$\\pm4$", "$\\pm1$", "$\\pm2$", "$\\pm4$", "broken at $\\pm4$"], rows,
          top=("& \\multicolumn{3}{c}{scenes in order} & \\multicolumn{3}{c}{median pan difference} & \\\\",
               "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}"))

    # E6: held-out test, steps 10-30%, and the two prompt edits
    df = pan_runs("cogx_pan_reg_confirm")
    assert len(df) == 216, len(df)
    b = df[df.kind == "base"]
    left, right = int((b.cam_dx > 0.2).sum()), int((b.cam_dx < -0.2).sum())
    print(f"cogx pan test: unsteered pans left {left}, right {right}, of {len(b)}; median |pan| "
          f"{b.cam_dx.abs().median():.2f}; CLIP {b["clip"].mean():.1f}")
    rows = []
    for a in [2.0, 4.0, 6.0]:
        j = pan_pairs_at(df, a)
        assert len(j) == 24, (a, len(j))
        d = j.cam_dx_p - j.cam_dx_m
        k = int((d > 0).sum())
        rows.append([f"steering, $\\pm{a:g}$", f"{k}/24", f"{int((d.groupby(j.prompt_id).mean() > 0).sum())}/12",
                     num(d.median()), f"{turned(j)}/{left + right}",
                     f"{pct(j.broken_p.mean())} / {pct(j.broken_m.mean())}",
                     f"{j.clip_p.mean():.1f} / {j.clip_m.mean():.1f}"])
        print(f"cogx pan +-{a:g}: {k}/24 ordered, sign test p = {sign_p(k, 24):.1e}; turned {turned(j)}; DINO mean "
              f"{pd.concat([j.dino_cos_p, j.dino_cos_m]).mean():.2f}")
    j = df[df.kind == "prompt_pos"].merge(df[df.kind == "prompt_neg"], on=["prompt_id", "seed"], suffixes=("_p", "_m"))
    assert len(j) == 24, len(j)
    d = j.cam_dx_p - j.cam_dx_m
    k = int((d > 0).sum())
    rows.append(["``left'' / ``right'' edits", f"{k}/24", f"{int((d.groupby(j.prompt_id).mean() > 0).sum())}/12",
                 num(d.median()), f"{turned(j)}/{left + right}", f"{pct(j.broken_p.mean())} / {pct(j.broken_m.mean())}",
                 f"{j.clip_p.mean():.1f} / {j.clip_m.mean():.1f}"])
    print(f"cogx pan edits: {k}/24 ordered, sign test p = {sign_p(k, 24):.2f}; 'left' moved left of the unsteered "
          f"video in {int((j.cam_dx_p > j.b_cam_dx_p).sum())}/24, 'right' moved right in "
          f"{int((j.cam_dx_m < j.b_cam_dx_m).sum())}/24")
    write("cogx_pan_test.tex", "lcccccc", ["", "pairs", "scenes", "median diff.", "turned", "broken", "CLIP"], rows,
          breaks={3})
    summ = sections(ROOT / "results" / "combined" / "vms_out" / "figures" / "cogx_pan_reg_confirm" / "summary.md")
    for r in section(summ, "Steering vs the prompt edit"):
        print(f"cogx pan steering minus edit at the edit's pan: {r['edit']} n={r['n']} LPIPS {r['ΔLPIPS']} "
              f"DINO {r['ΔDINO']} CLIP {r['ΔCLIP']}")


if __name__ == "__main__":
    main()
