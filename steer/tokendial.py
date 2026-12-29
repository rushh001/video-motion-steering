"""TokenDial's motion slider, run inside our Wan2.1 pipeline as a learned-slider baseline.

TokenDial (Liu et al., SIGGRAPH Asia 2026; github.com/ariannaliu/TokenDial, Apache-2.0) trains one vector per block,
`rgb_token` (30 x 1536 for Wan2.1-T2V-1.3B), with the generator frozen. Its released motion slider is in
third_party/tokendial/. The reference code (diffsynth/models/wan_video_dit.py and diffsynth/pipelines/wan_video.py
in that repository) uses it as follows, and this module does the same inside diffusers' WanPipeline:

* Injection. rgb_token[block] is added to the block's self-attention output before the block's gate, so that
  h <- h + gate * (self_attn(...) + rgb_token[block]). Here a forward hook on every block's `attn1` adds it.
* Identity anchor. In motion mode the first latent frame's tokens get nothing (tokens are ordered frame by frame,
  so these are the first H' x W' tokens).
* Guidance. The slider is its own guidance term at every step:
      v = v_uncond + g * (v_cond - v_uncond) + s * (v_cond_with_token - v_cond),
  where g is the usual guidance scale and s is TokenDial's `rgb_cfg_scale` (for the motion slider, negative s
  speeds the video up and positive s slows it down). Here the cond pass runs the transformer twice, plain and with
  the token, and returns v_cond + (s / g) * (v_cond_with_token - v_cond); the pipeline's own guidance step then
  gives exactly the formula above. Without guidance (g <= 1) the reference adds s * (...) to v_cond, as here.

Each slider video therefore costs three transformer passes per step instead of two.
"""
from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path

import torch


def load_token(path: str | Path) -> torch.Tensor:
    from safetensors.torch import load_file

    sd = load_file(str(path))
    if "rgb_token" not in sd:
        raise KeyError(f"{path} has no 'rgb_token' (keys: {sorted(sd)})")
    return sd["rgb_token"].float()


class TokenDial:
    def __init__(self, transformer, token: torch.Tensor):
        self.transformer = transformer
        blocks = transformer.blocks
        dim = transformer.config.num_attention_heads * transformer.config.attention_head_dim
        if tuple(token.shape) != (len(blocks), dim):
            raise ValueError(f"slider token has shape {tuple(token.shape)}, the model needs ({len(blocks)}, {dim})")
        param = next(transformer.parameters())
        self.token = token.to(device=param.device, dtype=param.dtype)
        self.patch = tuple(transformer.config.patch_size)
        self.on = False            # True only during the extra cond pass
        self.skip = 0              # tokens of the first latent frame in the current call
        self.scale = 0.0
        self.guidance = 1.0
        self._cond: torch.Tensor | None = None
        self.extra_passes = 0
        self._orig_forward = transformer.forward
        self._bound = self._forward  # one bound-method object, so detach() can recognise it
        transformer.forward = self._bound  # instance attribute: module hooks on the transformer still run
        self._handles = [b.attn1.register_forward_hook(self._hook(i)) for i, b in enumerate(blocks)]

    def detach(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()
        if self.transformer.__dict__.get("forward") is self._bound:
            del self.transformer.forward

    @contextmanager
    def session(self, cond: torch.Tensor, scale: float, guidance: float):
        """with dial.session(cond=..., scale=-3, guidance=5): pipe(...)"""
        self._cond, self.scale, self.guidance = cond, float(scale), float(guidance)
        self.extra_passes = 0
        try:
            yield self
        finally:
            self._cond, self.scale, self.on = None, 0.0, False

    def _hook(self, i: int):
        def hook(module, args, output):
            if not self.on:
                return None
            out = output[0] if isinstance(output, tuple) else output
            new = out.clone()
            new[:, self.skip:] += self.token[i].to(out.dtype)
            return (new,) + tuple(output[1:]) if isinstance(output, tuple) else new

        return hook

    def _is_cond(self, ehs) -> bool:
        c = self._cond
        if ehs is None or c is None:
            return False
        if ehs.data_ptr() == c.data_ptr():
            return True
        return ehs.shape == c.shape and torch.equal(ehs, c.to(ehs.dtype))

    def _forward(self, *args, **kwargs):
        ehs = kwargs.get("encoder_hidden_states", args[2] if len(args) > 2 else None)
        if self.scale == 0.0 or not self._is_cond(ehs):
            return self._orig_forward(*args, **kwargs)
        hs = kwargs.get("hidden_states", args[0] if args else None)
        self.skip = (hs.shape[3] // self.patch[1]) * (hs.shape[4] // self.patch[2])
        plain = self._orig_forward(*args, **kwargs)
        self.on = True
        try:
            dialled = self._orig_forward(*args, **kwargs)
        finally:
            self.on = False
        self.extra_passes += 1
        a, b = _sample(plain), _sample(dialled)
        k = self.scale / self.guidance if self.guidance > 1.0 else self.scale
        return _with_sample(plain, (a.float() + k * (b.float() - a.float())).to(a.dtype))


def _sample(out) -> torch.Tensor:
    return out[0] if isinstance(out, tuple) else out.sample


def _with_sample(out, x: torch.Tensor):
    if isinstance(out, tuple):
        return (x,) + tuple(out[1:])
    out.sample = x
    return out
