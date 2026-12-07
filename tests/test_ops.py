"""Unit tests for the steering maths and flow metrics. CPU only:  pytest -q"""
import torch

from steer import ops

torch.manual_seed(0)


def test_add_steer_moves_every_token_by_alpha_v():
    h, v = torch.randn(3, 7, 16), torch.randn(16)
    assert torch.allclose(ops.add_steer(h, v, 2.0) - h, (2.0 * v).expand_as(h))


def test_norm_preserving_keeps_token_lengths():
    h, v = torch.randn(2, 9, 32), torch.randn(32) * 5
    out = ops.norm_preserving_steer(h, v, 3.0)
    assert torch.allclose(out.norm(dim=-1), h.norm(dim=-1), atol=1e-4)


def test_cap_never_exceeds_hi_and_never_pulls_back():
    h, v = torch.randn(1, 500, 24), torch.randn(24)
    u = v / v.norm()
    p = h @ u
    hi = float(p.quantile(0.7))
    out = ops.capped_steer(h, v, alpha=10.0, lo=-1e9, hi=hi)
    q = out @ u
    below = p < hi
    assert torch.all(q[below] <= hi + 1e-4)                   # pushed up, but not past hi
    assert torch.all(q[below] >= p[below] - 1e-5)             # never moved backwards
    assert torch.allclose(q[~below], p[~below], atol=1e-5)    # already above hi: untouched
    perp_before = h - p.unsqueeze(-1) * u
    perp_after = out - q.unsqueeze(-1) * u
    assert torch.allclose(perp_before, perp_after, atol=1e-4)  # only the component along v changes


def test_cap_negative_alpha_uses_lo():
    h, v = torch.randn(1, 300, 12), torch.randn(12)
    u = v / v.norm()
    p = h @ u
    lo = float(p.quantile(0.3))
    q = ops.capped_steer(h, v, alpha=-10.0, lo=lo, hi=1e9) @ u
    above = p > lo
    assert torch.all(q[above] >= lo - 1e-4)
    assert torch.all(q[above] <= p[above] + 1e-5)


def test_cap_equals_add_when_range_is_wide():
    h, v = torch.randn(1, 50, 8), torch.randn(8)
    assert torch.allclose(ops.capped_steer(h, v, 1.5, lo=-1e9, hi=1e9), ops.add_steer(h, v, 1.5), atol=1e-4)


def test_step_windows_partition_all_steps():
    windows = [[0.0, 0.1], [0.1, 0.3], [0.3, 0.6], [0.6, 1.0]]
    steps = [s for w in windows for s in ops.step_window(w, 20)]
    assert sorted(steps) == list(range(20)) and len(steps) == len(set(steps))
    assert ops.step_window([0.0, 1.0], 20) == list(range(20))
    assert ops.step_window([0.0, 0.01], 20) == [0]  # at least one step


def test_warp_with_zero_flow_is_identity():
    img = torch.rand(2, 3, 16, 24)
    assert torch.allclose(ops.warp(img, torch.zeros(2, 2, 16, 24)), img, atol=1e-5)


def test_warp_shifts_by_integer_flow():
    img = torch.rand(1, 1, 10, 12)
    flow = torch.zeros(1, 2, 10, 12)
    flow[:, 0] = 2.0  # sample two pixels to the right
    out = ops.warp(img, flow)
    assert torch.allclose(out[..., :, :-2], img[..., :, 2:], atol=1e-5)


def test_warping_error_is_zero_for_static_video():
    frames = torch.rand(1, 3, 16, 16).repeat(4, 1, 1, 1)
    zero = torch.zeros(3, 2, 16, 16)
    assert ops.warping_error(frames, zero, zero) < 1e-6


def test_motion_stats_for_pure_camera_pan():
    flow = torch.zeros(3, 2, 8, 20)
    flow[:, 0] = 4.0  # everything moves 4 px right per frame
    m = ops.motion_stats(flow, width=20)
    assert abs(m["motion"] - 20.0) < 1e-5      # 4 px / 20 px = 20 % of width
    assert abs(m["cam_dx"] - 20.0) < 1e-5
    assert abs(m["motion_obj"]) < 1e-5         # no motion left after removing the camera
    assert abs(m["cam_zoom"]) < 1e-5           # a pan has no net flow away from the centre


def test_zoom_in_flows_away_from_the_centre():
    h, w = 9, 21
    ys, xs = torch.meshgrid(torch.arange(h) - (h - 1) / 2, torch.arange(w) - (w - 1) / 2, indexing="ij")
    flow = torch.stack([xs, ys]).float().unsqueeze(0).repeat(3, 1, 1, 1) * 0.1  # every pixel moves 10 % outward
    zoom_in, zoom_out = ops.motion_stats(flow, width=w), ops.motion_stats(-flow, width=w)
    assert zoom_in["cam_zoom"] > 0 > zoom_out["cam_zoom"]
    assert abs(zoom_in["cam_dx"]) < 1e-5 and abs(zoom_in["cam_dy"]) < 1e-5  # the median of a zoom is the centre
