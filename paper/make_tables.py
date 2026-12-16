"""Appendix tables for the paper, built from the analysis summaries (no numbers typed by hand).

    python paper/make_tables.py        # writes paper/tables/*.tex, which main.tex \\input's

Sources: results/combined/vms_out/figures/confirm/summary.md and vbench_summary.md (written by steer.analyze and
steer.vbench_eval from the confirmation sweep: 22 held-out prompts x 2 seeds, blocks 15-19).
"""
from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "results" / "combined" / "vms_out" / "figures" / "confirm"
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


def write(name: str, spec: str, header: list[str], rows: list[list[str]], breaks: set[int] = frozenset()) -> None:
    lines = [f"\\begin{{tabular}}{{{spec}}}", "\\toprule", " & ".join(header) + " \\\\", "\\midrule"]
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


if __name__ == "__main__":
    main()
