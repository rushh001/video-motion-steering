"""Matched-motion analysis on a hand-made table whose answers are known. CPU only."""
import numpy as np
import pandas as pd
import pytest

from steer.analyze import bootstrap_ci, family, matched_motion, place, prompt_matched


def row(kind, motion, warp, alpha=0.0, method="", lpips=np.nan, dino=np.nan, clip=30.0, pid="p0"):
    steer = kind == "steer"
    return {"key": f"{pid}|{kind}|{method}|{alpha}", "prompt_id": pid, "seed": 0, "kind": kind, "method": method,
            "vector_mode": "per_step" if steer else "", "layers": "b15-19" if steer else "",
            "window": "0.1-0.3" if steer else "", "alpha": alpha, "motion": motion, "warp_err": warp,
            "lpips_mean": lpips, "dino_cos": dino, "clip": clip}


def table(rows):
    df = pd.DataFrame(rows)
    df["family"] = df.apply(family, axis=1)
    df["place"] = df.apply(place, axis=1)
    return df


@pytest.fixture
def df():
    return table([
        row("base", 1.0, 0.010),
        row("steer", 2.0, 0.030, 0.5, "add", lpips=0.2, dino=0.9),
        row("steer", 3.0, 0.050, 1.0, "add", lpips=0.3, dino=0.8),
        row("steer", 2.5, 0.200, 2.0, "add", lpips=0.9, dino=0.1),  # breaking: motion falls, so the curve is cut here
        row("steer", 1.5, 0.012, 0.5, "cap", lpips=0.1, dino=0.95),
        row("steer", 2.0, 0.014, 1.0, "cap", lpips=0.15, dino=0.93),
        row("prompt_pos", 2.0, 0.020, lpips=0.4, dino=0.8, clip=31.0),
        row("base", 0.2, 0.010, pid="still"),
        row("steer", 0.1, 0.009, -0.5, "add", lpips=0.1, dino=0.9, pid="still"),
        row("base", 2.0, 0.010, pid="moving"),
        row("steer", 1.0, 0.008, -0.5, "add", lpips=0.2, dino=0.9, pid="moving"),
    ])


def test_matched_motion_interpolates_and_never_extrapolates(df):
    iso = matched_motion(df).set_index(["prompt_id", "family", "target"])
    assert iso.loc[("p0", "add", "+0.5"), "warp_err"] == pytest.approx(0.020)
    assert iso.loc[("p0", "add", "+0.5"), "lpips_mean"] == pytest.approx(0.1)  # the unsteered video counts as LPIPS 0
    assert iso.loc[("p0", "add", "+2"), "warp_err"] == pytest.approx(0.050)    # the breaking point is not used
    assert iso.loc[("p0", "cap", "+1"), "warp_err"] == pytest.approx(0.014)
    assert ("p0", "cap", "+2") not in iso.index                                # cap never reaches +2
    assert ("p0", "add", "+4") not in iso.index


def test_slowing_only_where_the_video_moves(df):
    iso = matched_motion(df)
    assert "still" not in set(iso["prompt_id"])
    hit = iso[(iso["prompt_id"] == "moving") & (iso["target"] == "-25%")]
    assert hit["warp_err"].item() == pytest.approx(0.009)


def test_prompt_matched_compares_at_the_prompts_own_motion(df):
    pm = prompt_matched(df).set_index("family")
    assert pm.loc["add", "warp_err"] == pytest.approx(0.010)
    assert pm.loc["add", "lpips_mean"] == pytest.approx(-0.2)
    assert pm.loc["cap", "warp_err"] == pytest.approx(-0.006)


def test_bootstrap_averages_within_prompts_first():
    mean, lo, hi = bootstrap_ci([1, 1, 1, 1, 5], groups=["a", "a", "a", "a", "b"])
    assert mean == pytest.approx(3.0)
    assert lo <= mean <= hi
