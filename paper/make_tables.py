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


if __name__ == "__main__":
    main()
