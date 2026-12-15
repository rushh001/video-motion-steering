"""Hooks that read or edit the output of every transformer block during generation (Wan or CogVideoX).

How the controller knows where it is:
* WanPipeline calls the transformer twice per denoising step: first with the prompt (cond), then with the
  negative prompt (uncond). A pre-hook on the transformer compares `encoder_hidden_states` with the prompt
  embedding passed to this generation; every cond pass starts a new step.
* CogVideoXPipeline calls it once per step with both passes in one batch: row 0 is the negative prompt (uncond),
  row 1 the prompt (cond). Every call starts a new step. Its blocks return (video tokens, text tokens).
* A forward hook on each block sees that block's video tokens, shape (batch, tokens, dim), with tokens ordered
  frame by frame. Depending on the mode it records a mean, samples projections, or returns an edited tensor.
"""
from __future__ import annotations

from contextlib import contextmanager

import torch

from . import ops


class SteeringController:
    MODES = ("off", "collect", "calibrate", "steer")

    def __init__(self, transformer):
        self.transformer = transformer
        # CogVideoX names its blocks transformer_blocks and batches the two guidance passes (see the module docstring)
        self.batched = hasattr(transformer, "transformer_blocks")
        self.blocks = transformer.transformer_blocks if self.batched else transformer.blocks
        self.num_layers = len(self.blocks)
        self.dim = transformer.config.num_attention_heads * transformer.config.attention_head_dim
        self.device = next(transformer.parameters()).device
        self._handles: list = []
        self.mode = "off"
        self.num_steps = 0
        self.step = -1
        self.branch: str | None = None
        self._cond: torch.Tensor | None = None
        self.nonfinite = 0
        self.edits = 0

    # ------------------------------------------------------------ wiring

    def attach(self) -> "SteeringController":
        if not self._handles:
            self._handles.append(self.transformer.register_forward_pre_hook(self._pre_hook, with_kwargs=True))
            for i, block in enumerate(self.blocks):
                self._handles.append(block.register_forward_hook(self._block_hook(i)))
        return self

    def detach(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()

    @contextmanager
    def session(self, mode: str, **kwargs):
        """with ctrl.session("collect", cond=..., num_steps=20): pipe(...)"""
        if mode not in self.MODES[1:]:
            raise ValueError(f"unknown mode {mode!r}")
        getattr(self, f"_start_{mode}")(**kwargs)
        try:
            yield self
        finally:
            self.mode = "off"
            self._cond = None

    def _reset(self, cond: torch.Tensor, num_steps: int, mode: str) -> None:
        self._cond, self.num_steps, self.mode = cond, num_steps, mode
        self.step, self.branch, self.nonfinite, self.edits = -1, None, 0, 0

    def steps_seen(self) -> int:
        return self.step + 1

    # ------------------------------------------------------------ modes

    def _start_collect(self, cond: torch.Tensor, num_steps: int) -> None:
        """Record the mean over all video tokens of every block output, on the cond pass, at every step."""
        self.record = torch.zeros(num_steps, self.num_layers, self.dim, device=self.device, dtype=torch.float32)
        self._reset(cond, num_steps, "collect")

    def _start_calibrate(self, cond: torch.Tensor, num_steps: int, unit: torch.Tensor,
                         tokens_per_site: int = 512, seed: int = 0) -> None:
        """Sample projections h . u of random tokens at every (step, block), on the cond pass."""
        self.unit = unit.to(device=self.device, dtype=torch.float32)  # (S, L, D), unit length
        self.samples = torch.zeros(num_steps, self.num_layers, tokens_per_site, device=self.device)
        self._rng = torch.Generator().manual_seed(int(seed))
        self._reset(cond, num_steps, "calibrate")

    def _start_steer(self, cond: torch.Tensor, num_steps: int, vectors: torch.Tensor, method: str, alpha: float,
                     layers, steps, branches=("cond",), lo: torch.Tensor | None = None,
                     hi: torch.Tensor | None = None) -> None:
        """Edit block outputs at the chosen (step, block) sites.

        vectors: (S, L, D) per-step vectors, or (L, D) for one shared vector per block.
        method:  "add", "norm" or "cap" (cap needs lo and hi, each (S, L)).
        """
        if method not in ("add", "norm", "cap"):
            raise ValueError(f"unknown method {method!r}")
        if method == "cap" and (lo is None or hi is None):
            raise ValueError("method 'cap' needs calibrated lo/hi ranges (run steer.calibrate)")
        if method == "cap" and vectors.dim() != 3:
            raise ValueError("method 'cap' needs per-step vectors; its ranges are measured per step")
        self.vectors = vectors.to(device=self.device, dtype=torch.float32)
        self.method, self.alpha = method, float(alpha)
        self.layers, self.steps, self.branches = set(layers), set(steps), set(branches)
        self.lo = None if lo is None else lo.to(self.device, torch.float32)
        self.hi = None if hi is None else hi.to(self.device, torch.float32)
        self._reset(cond, num_steps, "steer")

    # ------------------------------------------------------------ hooks

    def _is_cond(self, ehs) -> bool:
        c = self._cond
        if ehs is None or c is None:
            return False
        if ehs.data_ptr() == c.data_ptr():
            return True
        return ehs.shape == c.shape and torch.equal(ehs, c.to(ehs.dtype))

    def _pre_hook(self, module, args, kwargs):
        if self.mode == "off":
            return None
        if self.batched:
            self.branch = "both"
            self.step += 1
            return None
        ehs = kwargs.get("encoder_hidden_states")
        if ehs is None and len(args) >= 3:
            ehs = args[2]
        self.branch = "cond" if self._is_cond(ehs) else "uncond"
        if self.branch == "cond":
            self.step += 1
        return None

    def _block_hook(self, layer: int):
        def hook(module, args, output):
            if self.mode == "off" or not 0 <= self.step < self.num_steps:
                return None
            h = output[0] if isinstance(output, tuple) else output
            rows = self._rows(h)  # which batch row holds which pass
            new = None
            if self.mode == "collect":
                if "cond" in rows:
                    self.record[self.step, layer] = h[rows["cond"]].float().mean(dim=0)
            elif self.mode == "calibrate":
                if "cond" in rows:
                    self._sample(h[rows["cond"]], layer)
            elif self.mode == "steer":
                chosen = [r for b, r in rows.items() if b in self.branches]
                if chosen and self.step in self.steps and layer in self.layers:
                    if len(chosen) == h.shape[0]:
                        new = self._edit(h, layer)
                    else:
                        new = h.clone()
                        new[chosen] = self._edit(h[chosen], layer)
            if new is None:
                return None
            return (new,) + tuple(output[1:]) if isinstance(output, tuple) else new

        return hook

    def _rows(self, h: torch.Tensor) -> dict[str, int]:
        if not self.batched:
            return {self.branch: 0}
        if h.shape[0] != 2:
            raise RuntimeError(f"expected a batch of 2 (uncond, cond), got {h.shape[0]}: is guidance off?")
        return {"uncond": 0, "cond": 1}

    def _sample(self, h: torch.Tensor, layer: int) -> None:
        """h: one pass's tokens, (tokens, dim)."""
        p = h.float() @ self.unit[self.step, layer]  # (tokens,)
        k = self.samples.shape[-1]
        if p.shape[0] < k:
            raise ValueError(f"only {p.shape[0]} tokens per block, fewer than tokens_per_site={k}")
        idx = torch.randperm(p.shape[0], generator=self._rng)[:k].to(p.device)
        self.samples[self.step, layer] = p[idx]

    def _edit(self, h: torch.Tensor, layer: int) -> torch.Tensor:
        s = self.step
        v = self.vectors[layer] if self.vectors.dim() == 2 else self.vectors[s, layer]
        x = h.float()
        if self.method == "add":
            y = ops.add_steer(x, v, self.alpha)
        elif self.method == "norm":
            y = ops.norm_preserving_steer(x, v, self.alpha)
        else:
            y = ops.capped_steer(x, v, self.alpha, self.lo[s, layer], self.hi[s, layer])
        y = y.to(h.dtype)
        self.edits += 1
        if not torch.isfinite(y).all():
            self.nonfinite += 1
        return y
