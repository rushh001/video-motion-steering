"""Tensor maths used by the hooks and the metrics.

Kept free of model code so every function can be unit-tested on CPU (see tests/test_ops.py).
Shapes: hidden states h are (..., D); a steering vector v is (D,).
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


# ---------------------------------------------------------------- steering

def add_steer(h: torch.Tensor, v: torch.Tensor, alpha: float) -> torch.Tensor:
    """Plain activation addition (CAA): h' = h + alpha * v on every token."""
    return h + alpha * v


def norm_preserving_steer(h: torch.Tensor, v: torch.Tensor, alpha: float, eps: float = 1e-6) -> torch.Tensor:
    """Add alpha * v, then rescale every token back to its original length."""
    out = h + alpha * v
    return out * (h.norm(dim=-1, keepdim=True) / out.norm(dim=-1, keepdim=True).clamp_min(eps))


def capped_steer(h: torch.Tensor, v: torch.Tensor, alpha: float, lo: float, hi: float) -> torch.Tensor:
    """Range-capped steering.

    Each token moves along u = v / |v| by alpha * |v|, but its projection p = h . u is never pushed past the
    natural range: above `hi` when alpha > 0, below `lo` when alpha < 0. A token already beyond the limit is
    left alone rather than pulled back, so the edit never works against the steering direction.
    """
    norm_v = v.norm().clamp_min(1e-12)
    u = v / norm_v
    p = h @ u
    shift = alpha * norm_v
    if alpha >= 0:
        limit = torch.as_tensor(hi, dtype=p.dtype, device=p.device)
        target = torch.maximum(p, torch.minimum(p + shift, limit))
    else:
        limit = torch.as_tensor(lo, dtype=p.dtype, device=p.device)
        target = torch.minimum(p, torch.maximum(p + shift, limit))
    return h + (target - p).unsqueeze(-1) * u


def step_window(window, num_steps: int) -> list[int]:
    """Denoising-step indices covered by a window given as fractions [a, b) of the run, e.g. [0.0, 0.3]."""
    a, b = float(window[0]), float(window[1])
    if not 0.0 <= a < b <= 1.0:
        raise ValueError(f"step window must satisfy 0 <= a < b <= 1, got {window}")
    start = int(round(a * num_steps))
    end = max(int(round(b * num_steps)), start + 1)
    return list(range(start, min(end, num_steps)))


# ---------------------------------------------------------------- optical-flow metrics

def warp(img: torch.Tensor, flow: torch.Tensor) -> torch.Tensor:
    """Backward warping: sample img (N, C, H, W) at x + flow(x). flow is (N, 2, H, W) in pixels, channel 0 = dx."""
    _, _, h, w = img.shape
    ys, xs = torch.meshgrid(
        torch.arange(h, device=img.device, dtype=img.dtype),
        torch.arange(w, device=img.device, dtype=img.dtype),
        indexing="ij",
    )
    x = xs.unsqueeze(0) + flow[:, 0]
    y = ys.unsqueeze(0) + flow[:, 1]
    grid = torch.stack((2.0 * x / max(w - 1, 1) - 1.0, 2.0 * y / max(h - 1, 1) - 1.0), dim=-1)
    return F.grid_sample(img, grid, mode="bilinear", padding_mode="border", align_corners=True)


def visible_mask(flow_fw: torch.Tensor, flow_bw: torch.Tensor) -> torch.Tensor:
    """1 where forward and backward flow agree (pixel visible in both frames), 0 where occluded.

    Standard forward-backward check: |f_fw + f_bw(x + f_fw)|^2 < 0.01 (|f_fw|^2 + |f_bw(x + f_fw)|^2) + 0.5
    """
    bw_at_fw = warp(flow_bw, flow_fw)
    diff = (flow_fw + bw_at_fw).pow(2).sum(1)
    mag = flow_fw.pow(2).sum(1) + bw_at_fw.pow(2).sum(1)
    return (diff < 0.01 * mag + 0.5).to(flow_fw.dtype)


def warping_error(frames: torch.Tensor, flow_fw: torch.Tensor, flow_bw: torch.Tensor) -> float:
    """Mean L1 colour error between each frame and the next frame warped back onto it, over visible pixels.

    frames: (F, 3, H, W) in [0, 1]; flow_fw[i] maps frame i to i+1; flow_bw[i] maps frame i+1 to i.
    """
    cur, nxt = frames[:-1], frames[1:]
    warped = warp(nxt, flow_fw)
    mask = visible_mask(flow_fw, flow_bw).unsqueeze(1)
    err = (cur - warped).abs().mean(1, keepdim=True) * mask
    return float(err.sum() / mask.sum().clamp_min(1.0))


def motion_stats(flow_fw: torch.Tensor, width: int) -> dict[str, float]:
    """Motion summary from forward flows (N, 2, H, W), in % of frame width per frame.

    motion      mean flow length (all motion, including the camera)
    motion_obj  mean flow length after subtracting each frame's median flow (camera motion removed)
    cam_dx/dy   mean of the per-frame median flow (positive dx = content moves right)
    cam_zoom    mean flow component pointing away from the frame centre (positive = zoom in or moving forward)
    """
    scale = 100.0 / width
    med = flow_fw.flatten(2).median(dim=2).values  # (N, 2)
    obj = (flow_fw - med[:, :, None, None]).norm(dim=1)
    h, w = flow_fw.shape[-2:]
    ys, xs = torch.meshgrid(torch.arange(h, dtype=flow_fw.dtype, device=flow_fw.device) - (h - 1) / 2,
                            torch.arange(w, dtype=flow_fw.dtype, device=flow_fw.device) - (w - 1) / 2, indexing="ij")
    radial = (flow_fw[:, 0] * xs + flow_fw[:, 1] * ys) / torch.sqrt(xs ** 2 + ys ** 2).clamp_min(1.0)
    return {
        "motion": float(flow_fw.norm(dim=1).mean()) * scale,
        "motion_obj": float(obj.mean()) * scale,
        "cam_dx": float(med[:, 0].mean()) * scale,
        "cam_dy": float(med[:, 1].mean()) * scale,
        "cam_zoom": float(radial.mean()) * scale,
    }
