"""Load the video pipeline (Wan or CogVideoX) for GPU work, run one generation, and serve cached text embeddings."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

GEN_KEYS = ("height", "width", "num_frames", "num_inference_steps", "guidance_scale")


def _cogvideox_pipeline(m: dict):
    """CogVideoX without its T5 text encoder. `model.family: cogvideox` in the config selects it."""
    from diffusers import AutoencoderKLCogVideoX, CogVideoXDDIMScheduler, CogVideoXPipeline, CogVideoXTransformer3DModel

    transformer = CogVideoXTransformer3DModel.from_pretrained(
        m["id"], subfolder="transformer", torch_dtype=getattr(torch, m["transformer_dtype"])
    )
    vae = AutoencoderKLCogVideoX.from_pretrained(m["id"], subfolder="vae", torch_dtype=getattr(torch, m["vae_dtype"]))
    scheduler = CogVideoXDDIMScheduler.from_pretrained(m["id"], subfolder="scheduler")
    return CogVideoXPipeline(tokenizer=None, text_encoder=None, vae=vae, transformer=transformer, scheduler=scheduler)


def load_pipeline(cfg: dict, device: str = "cuda"):
    """The pipeline without its text encoder (Wan's is 22.7 GB): prompts arrive as cached embeddings instead."""
    m = cfg["model"]
    if m.get("family", "wan") == "cogvideox":
        pipe = _cogvideox_pipeline(m)
        pipe.to(device)
        pipe.set_progress_bar_config(disable=True)
        if cfg["generation"].get("vae_tiling"):
            pipe.vae.enable_tiling()
            pipe.vae.enable_slicing()
        return pipe
    from diffusers import AutoencoderKLWan, UniPCMultistepScheduler, WanPipeline, WanTransformer3DModel

    transformer = WanTransformer3DModel.from_pretrained(
        m["id"], subfolder="transformer", torch_dtype=getattr(torch, m["transformer_dtype"])
    )
    vae = AutoencoderKLWan.from_pretrained(m["id"], subfolder="vae", torch_dtype=getattr(torch, m["vae_dtype"]))
    scheduler = UniPCMultistepScheduler.from_config(
        UniPCMultistepScheduler.load_config(m["id"], subfolder="scheduler"), flow_shift=m["flow_shift"]
    )
    pipe = WanPipeline(tokenizer=None, text_encoder=None, vae=vae, scheduler=scheduler, transformer=transformer)
    pipe.to(device)
    pipe.set_progress_bar_config(disable=True)
    if cfg["generation"].get("vae_tiling") and hasattr(pipe.vae, "enable_tiling"):
        pipe.vae.enable_tiling()
    return pipe


def generate(pipe, cfg: dict, cond: torch.Tensor, neg: torch.Tensor, seed: int, latent_only: bool = False):
    """One video. Returns uint8 frames (F, H, W, 3), or None when latent_only (skips the VAE decode)."""
    g = cfg["generation"]
    generator = torch.Generator(device=pipe._execution_device).manual_seed(int(seed))
    out = pipe(
        prompt_embeds=cond,
        negative_prompt_embeds=neg,
        height=g["height"],
        width=g["width"],
        num_frames=g["num_frames"],
        num_inference_steps=g["num_inference_steps"],
        guidance_scale=g["guidance_scale"],
        generator=generator,
        output_type="latent" if latent_only else "np",
    )
    if latent_only:
        return None
    frames = np.asarray(out.frames[0], dtype=np.float32)
    return (np.clip(frames, 0.0, 1.0) * 255.0).round().astype(np.uint8)


def fingerprint(cfg: dict) -> dict:
    """The settings a recorded vector depends on."""
    g = cfg["generation"]
    return {"model": cfg["model"]["id"], "flow_shift": cfg["model"]["flow_shift"], **{k: g[k] for k in GEN_KEYS}}


def check_fingerprint(saved: dict, cfg: dict, what: str, ignore: tuple[str, ...] = ()) -> None:
    """`ignore` names settings that may differ, e.g. num_frames to apply 17-frame vectors to longer clips."""
    current = fingerprint(cfg)
    if {k: v for k, v in saved.items() if k not in ignore} != {k: v for k, v in current.items() if k not in ignore}:
        raise ValueError(
            f"{what} was recorded with {saved}, but this config uses {current}. "
            "Use the same generation settings, or record again with this config."
        )


class TextCache:
    """Text embeddings computed once on the laptop by steer.text_cache.

    Each entry holds only the real tokens (n, 4096). `get` zero-pads to 512 tokens, exactly as WanPipeline does
    internally, and returns a tensor on the GPU in the transformer's dtype. A CogVideoX cache holds every prompt
    already padded to its 226 tokens (its pipeline encodes the padding too), so nothing is added; the length comes
    from the cache's own meta.
    """

    def __init__(self, path: str | Path, device, dtype: torch.dtype, max_len: int = 512):
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Text cache {path} not found. Run `python -m steer.text_cache` on the laptop first.")
        data = torch.load(path, map_location="cpu")
        self.embeds: dict[str, torch.Tensor] = data["embeds"]
        self.meta = data.get("meta", {})
        self.device, self.dtype, self.max_len = device, dtype, int(self.meta.get("max_len", max_len))

    def _row(self, prompt: str) -> torch.Tensor:
        try:
            return self.embeds[prompt]
        except KeyError:
            raise KeyError(f"Prompt not in text cache (re-run steer.text_cache): {prompt!r}") from None

    def get(self, prompt: str, shift: torch.Tensor | None = None) -> torch.Tensor:
        """Padded embedding (1, 512, 4096). `shift` (4096,) is added to the real tokens (text-embedding baseline)."""
        e = self._row(prompt).float()
        if shift is not None:
            e = e + shift.float()
        x = torch.zeros(1, self.max_len, e.shape[-1], dtype=torch.float32)
        x[0, : e.shape[0]] = e
        return x.to(device=self.device, dtype=self.dtype)

    def mean_token(self, prompt: str) -> torch.Tensor:
        return self._row(prompt).float().mean(0)

    def direction(self, pairs: list[dict]) -> torch.Tensor:
        """Mean over pairs of (mean token of pos prompt - mean token of neg prompt): the text-embedding baseline."""
        return torch.stack([self.mean_token(p["pos"]) - self.mean_token(p["neg"]) for p in pairs]).mean(0)
