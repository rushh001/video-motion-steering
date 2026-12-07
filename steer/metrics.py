"""Video metrics.

motion, motion_obj, cam_dx, cam_dy   optical flow (RAFT), in % of frame width per frame
cam_zoom                             flow pointing away from the frame centre (zoom in, moving forward), same units
warp_err                           temporal artifacts: next frame warped back by flow vs current frame, L1 on
                                     visible pixels (forward-backward check)
lpips_first, lpips_mean, dino_cos    scene preservation against the unsteered video with the same seed
clip                                 frames vs the neutral prompt, cosine x 100

VBench scores are computed separately on the saved videos (see docs/04_HOW_TO_RUN.md).
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F

from . import ops

FIELDS = ("motion", "motion_obj", "cam_dx", "cam_dy", "cam_zoom", "warp_err", "lpips_first", "lpips_mean", "dino_cos",
          "clip")


def _features(out) -> torch.Tensor:
    """CLIP get_*_features: transformers 4 returns the projected tensor, transformers 5 a model output with the
    projected features in pooler_output."""
    return out if torch.is_tensor(out) else out.pooler_output


class MetricSuite:
    def __init__(self, metrics_cfg: dict, device: str = "cuda"):
        self.cfg = metrics_cfg
        self.device = torch.device(device)
        self._raft = None
        self._lpips = None
        self._dino = None
        self._clip = None

    # ------------------------------------------------------------ models (loaded on first use)

    def _raft_model(self):
        if self._raft is None:
            from torchvision.models.optical_flow import (Raft_Large_Weights, Raft_Small_Weights, raft_large,
                                                         raft_small)
            if self.cfg.get("flow_model") == "raft_large":
                weights, model = Raft_Large_Weights.DEFAULT, raft_large
            else:
                weights, model = Raft_Small_Weights.DEFAULT, raft_small
            self._raft = model(weights=weights).eval().to(self.device)
            self._raft_tf = weights.transforms()
        return self._raft

    def _lpips_model(self):
        if self._lpips is None:
            import lpips

            self._lpips = lpips.LPIPS(net="alex", verbose=False).eval().to(self.device)
        return self._lpips

    def _dino_model(self):
        if self._dino is None:
            from transformers import AutoImageProcessor, AutoModel

            name = self.cfg["dino_model"]
            self._dino = (AutoImageProcessor.from_pretrained(name), AutoModel.from_pretrained(name).eval().to(self.device))
        return self._dino

    def _clip_model(self):
        if self._clip is None:
            from transformers import CLIPModel, CLIPProcessor

            name = self.cfg["clip_model"]
            self._clip = (CLIPProcessor.from_pretrained(name), CLIPModel.from_pretrained(name).eval().to(self.device))
        return self._clip

    # ------------------------------------------------------------ helpers

    def _to_tensor(self, frames: np.ndarray, scale: float = 1.0) -> torch.Tensor:
        """uint8 (F, H, W, 3) -> float (F, 3, H', W') in [0, 1] on device; H', W' multiples of 8."""
        x = torch.from_numpy(frames).to(self.device).permute(0, 3, 1, 2).float() / 255.0
        h, w = x.shape[-2:]
        nh, nw = max(8, int(h * scale) // 8 * 8), max(8, int(w * scale) // 8 * 8)
        if (nh, nw) != (h, w):
            x = F.interpolate(x, size=(nh, nw), mode="bilinear", align_corners=False, antialias=True)
        return x

    def _pick(self, n: int) -> np.ndarray:
        k = min(n, int(self.cfg.get("frames_for_image_metrics", 8)))
        return np.unique(np.linspace(0, n - 1, k).round().astype(int))

    @torch.no_grad()
    def _flows(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        raft = self._raft_model()
        a, b = x[:-1], x[1:]
        fw, bw = [], []
        for i in range(0, a.shape[0], 4):
            p1, p2 = self._raft_tf(a[i:i + 4], b[i:i + 4])
            fw.append(raft(p1, p2)[-1])
            q1, q2 = self._raft_tf(b[i:i + 4], a[i:i + 4])
            bw.append(raft(q1, q2)[-1])
        return torch.cat(fw), torch.cat(bw)

    # ------------------------------------------------------------ public

    @torch.no_grad()
    def compute(self, frames: np.ndarray, prompt: str, ref: np.ndarray | None = None) -> dict[str, float]:
        """All metrics for one video. `ref` is the unsteered video with the same prompt and seed."""
        out = {k: math.nan for k in FIELDS}

        x = self._to_tensor(frames, float(self.cfg.get("flow_scale", 0.5)))
        fw, bw = self._flows(x)
        out.update(ops.motion_stats(fw, width=x.shape[-1]))
        out["warp_err"] = ops.warping_error(x, fw, bw)

        idx = self._pick(len(frames))
        imgs = [frames[i] for i in idx]
        processor, clip = self._clip_model()
        inputs = processor(text=[prompt], images=imgs, return_tensors="pt", padding=True,
                           truncation=True).to(self.device)
        img = F.normalize(_features(clip.get_image_features(pixel_values=inputs["pixel_values"])), dim=-1)
        txt = F.normalize(_features(clip.get_text_features(input_ids=inputs["input_ids"],
                                                           attention_mask=inputs["attention_mask"])), dim=-1)
        out["clip"] = float((img @ txt.T).mean()) * 100.0

        if ref is not None:
            n = min(len(frames), len(ref))
            idx = self._pick(n)
            a = self._to_tensor(frames[idx]) * 2 - 1
            b = self._to_tensor(ref[idx]) * 2 - 1
            d = self._lpips_model()(a, b).flatten()
            out["lpips_first"] = float(d[0])
            out["lpips_mean"] = float(d.mean())
            dproc, dino = self._dino_model()
            fa = dino(**dproc(images=list(frames[idx]), return_tensors="pt").to(self.device)).pooler_output
            fb = dino(**dproc(images=list(ref[idx]), return_tensors="pt").to(self.device)).pooler_output
            out["dino_cos"] = float(F.cosine_similarity(fa, fb, dim=-1).mean())
        return out
