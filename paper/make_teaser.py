"""Teaser figure: frames from two examples, each chosen to sit near the average effect (not the best case).

    python paper/make_teaser.py        # writes paper/figures/fig_teaser.{pdf,png}

(a) Speed, Wan2.1-1.3B confirmation run: the unsteered video, the steered video whose measured speed is closest to
    the prompt edit's, and the "very fast" prompt edit. Its LPIPS advantage (0.12) is close to the mean (0.11-0.16).
(b) Pan, regression vector at alpha = -1 and +1: the pair whose difference in pan (0.67) is the median of the 40.
The clips are in paper/teaser_src (copied from the sweeps); the numbers in the labels are read from the sweep CSVs.
"""
from __future__ import annotations

import glob
from pathlib import Path

import imageio.v3 as iio
import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
SRC = HERE / "teaser_src"
SWEEP = HERE.parent / "results" / "combined" / "vms_out" / "sweep"
FRAMES = [0, 8, 16]
INK, MUTED = "#1f2328", "#57606a"


def rows(name: str) -> pd.DataFrame:
    d = pd.concat(pd.read_csv(f) for f in glob.glob(str(SWEEP / name / "results*.csv"))).drop_duplicates("key")
    return d.set_index("key")


def clip(key: str):
    return iio.imread(SRC / (key.replace("|", "__") + ".mp4"), plugin="FFMPEG")


def main() -> None:
    sp, pn = rows("confirm"), rows("pan_reg_confirm")
    s_keys = ["eval_speed_21|s0|base", "eval_speed_21|s0|add|per_step|b15-19|w0.10-0.30|a+0.50",
              "eval_speed_21|s0|prompt_pos"]
    p_keys = ["eval_pan_10|s1|add|per_step|b15-19|w0.10-0.30|a-1.00", "eval_pan_10|s1|base",
              "eval_pan_10|s1|add|per_step|b15-19|w0.10-0.30|a+1.00"]
    s, p = sp.loc[s_keys], pn.loc[p_keys]
    s_lab = [f"unsteered: motion {s.motion.iloc[0]:.2f}",
             f"steered, $\\alpha$ = 0.5: motion {s.motion.iloc[1]:.2f}, LPIPS to unsteered {s.lpips_mean.iloc[1]:.2f}",
             f"prompt + \"very fast\": motion {s.motion.iloc[2]:.2f}, LPIPS to unsteered {s.lpips_mean.iloc[2]:.2f}"]
    p_lab = [f"steered, $\\alpha$ = $-$1: pan {p.cam_dx.iloc[0]:+.2f}".replace("-0", "$-$0"),
             f"unsteered: pan {p.cam_dx.iloc[1]:+.2f}".replace("-0", "$-$0"),
             f"steered, $\\alpha$ = +1: pan {p.cam_dx.iloc[2]:+.2f}"]

    fig = plt.figure(figsize=(7.0, 2.95))  # two columns wide
    w, h, gap, pitch = 0.1575, 0.225, 0.006, 0.295    # frame width and height, gap, row pitch (figure units)
    slit = 0.60                                       # (b): the pixel row, as a share of the height, shown over time
    for block, (keys, labels, x0, title) in enumerate([
            (s_keys, s_lab, 0.004, "(a) Speed: steering vs rewording the prompt"),
            (p_keys, p_lab, 0.512, "(b) Camera pan: one vector, both directions")]):
        fig.text(x0, 0.992, title, fontsize=7.6, fontweight="bold", color=INK, va="top", ha="left")
        for r, (key, label) in enumerate(zip(keys, labels)):
            y = 0.67 - r * pitch
            fig.text(x0, y + h + 0.01, label, fontsize=6.4, color=INK, va="bottom", ha="left")
            frames = clip(key)
            row = int(slit * frames.shape[1])
            # (a): three frames. (b): first and last frame, then that pixel row at every frame (time runs down),
            # where a pan shows as slanted streaks.
            shown = [(frames[f], f"frame {f + 1}") for f in (FRAMES if block == 0 else [FRAMES[0], FRAMES[-1]])]
            if block == 1:
                shown.append((frames[:, row - 2: row + 3].mean(1).astype("uint8"), "marked row over time"))
            for c, (img, name) in enumerate(shown):
                ax = fig.add_axes([x0 + c * (w + gap), y, w, h])
                ax.imshow(img, aspect="auto", interpolation="nearest"); ax.set_xticks([]); ax.set_yticks([])
                for sp_ in ax.spines.values():
                    sp_.set_visible(False)
                if block == 1 and c < 2:
                    ax.axhline(row, color="white", lw=0.6, ls=(0, (3, 2)), alpha=0.9)
                if r == 2:
                    ax.set_xlabel(name, fontsize=5.8, color=MUTED, labelpad=1.5)
    out = HERE / "figures"
    fig.savefig(out / "fig_teaser.pdf", dpi=300)
    fig.savefig(out / "fig_teaser.png", dpi=200)
    print("motion", s.motion.round(2).tolist(), "lpips", s.lpips_mean.round(2).tolist(), "pan", p.cam_dx.round(2).tolist())


if __name__ == "__main__":
    main()
