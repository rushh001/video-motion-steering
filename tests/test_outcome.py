"""Outcome-labelled vectors (steer.outcome) on synthetic activations. CPU only."""
import torch

from steer.outcome import label, outcome_vectors


def test_vector_finds_the_direction_and_ignores_scene_content():
    torch.manual_seed(0)
    steps, blocks, dim = 3, 4, 16
    direction = torch.zeros(dim)
    direction[0] = 1.0
    scenes, labels, records = [], [], []
    for s in range(10):
        content = torch.randn(dim) * 5  # differs per scene; scenes 0-4 mostly "pos", 5-9 mostly "neg"
        for r in range(6):
            lab = 1 if (r < 4) == (s < 5) else -1
            x = content + lab * direction + 0.1 * torch.randn(steps, blocks, dim)
            scenes.append(f"s{s}")
            labels.append(lab)
            records.append(x)
    out = outcome_vectors(torch.stack(records), torch.tensor(labels), scenes, {f"s{s}" for s in range(8)})
    unit = out["v"] / out["norm"][..., None]
    assert (unit[..., 0] > 0.95).all()  # the planted direction, not scene content (which is 5x larger)
    assert (out["heldout_pair_acc"] == 1).all() and out["n_scenes_both"] == 8


def test_label_uses_the_margin():
    import pandas as pd

    assert label(pd.Series([0.5, 0.1, -0.1, -0.3]), 0.2).tolist() == [1, 0, 0, -1]


def test_regression_separates_direction_from_amount_of_motion():
    # Like pan on 4 Nov 2026: one direction is rare, and runs that pan further also move more overall. The group
    # difference then mixes "pans left" with "moves more"; the regression with motion held fixed does not.
    from steer.outcome import outcome_regression

    torch.manual_seed(0)
    steps, blocks, dim = 2, 3, 16
    direction, busy = torch.zeros(dim), torch.zeros(dim)
    direction[0], busy[1] = 1.0, 1.0
    scenes, measures, motions, records = [], [], [], []
    for s in range(12):
        content = torch.randn(dim) * 5
        for r in range(8):
            dx = float(torch.randn(1)) * 0.3 + 0.3        # mostly positive
            motion = abs(dx) + 0.5 * float(torch.rand(1))  # bigger pans move more
            records.append(content + dx * direction + 2 * motion * busy + 0.05 * torch.randn(steps, blocks, dim))
            scenes.append(f"s{s}")
            measures.append(dx)
            motions.append(motion)
    measure = torch.tensor(measures)
    labels = (measure >= 0.2).long() - (measure <= -0.2).long()
    train = {f"s{s}" for s in range(9)}
    reg = outcome_regression(torch.stack(records), measure, torch.tensor(motions)[:, None], labels, scenes, train)
    diff = outcome_vectors(torch.stack(records), labels, scenes, train, measure, torch.tensor(motions)[:, None])
    unit = reg["v"] / reg["norm"][..., None]
    assert (unit[..., 0] > 0.95).all() and (unit[..., 1].abs() < 0.2).all()
    assert (diff["v"][..., 1].abs() > 0.3).all()  # the group difference picks up "moves more"
    assert (reg["heldout_corr"] > 0.9).all()
    assert (reg["heldout_leak"].abs() < 0.5).all() and (diff["heldout_leak"] > 0.9).all()
    one_sided = outcome_regression(torch.stack(records), measure, torch.tensor(motions)[:, None], labels.clamp(min=0),
                                   scenes, train)  # no "-" runs at all: still a vector, scaled by the spread
    assert one_sided["gap_from"] != "labelled groups" and torch.allclose(one_sided["v"] / one_sided["gap"],
                                                                         reg["v"] / reg["gap"])
