"""TokenDial port on a fake Wan-like transformer: blocks with an `attn1` submodule, 5-D latents patchified 1x2x2 and
flattened frame by frame, called like WanPipeline calls Wan (cond pass, then uncond pass, keyword args)."""
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from steer.tokendial import TokenDial

HEADS, HEAD_DIM, LAYERS = 2, 4, 3
DIM = HEADS * HEAD_DIM
FRAMES, H, W = 3, 4, 6                # latent size; 1x2x2 patches give 2 x 3 = 6 tokens per frame
PER_FRAME = (H // 2) * (W // 2)
G = 5.0                               # guidance scale


class FakeBlock(nn.Module):
    def __init__(self, seed: int):
        super().__init__()
        torch.manual_seed(seed)
        self.attn1 = nn.Linear(DIM, DIM)  # token-wise, so frames do not mix
        self.gate = 0.5 + seed

    def forward(self, hidden_states, encoder_hidden_states, temb, rotary_emb):
        h = hidden_states + self.gate * self.attn1(hidden_states)
        return h + encoder_hidden_states.mean()


class FakeTransformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(num_attention_heads=HEADS, attention_head_dim=HEAD_DIM, patch_size=(1, 2, 2))
        self.blocks = nn.ModuleList(FakeBlock(i) for i in range(LAYERS))

    def forward(self, hidden_states, timestep, encoder_hidden_states, attention_kwargs=None, return_dict=False):
        x = nn.functional.avg_pool3d(hidden_states, (1, 2, 2))  # (B, DIM, F, H/2, W/2)
        h = x.flatten(2).transpose(1, 2)                          # tokens frame by frame
        for block in self.blocks:
            h = block(h, encoder_hidden_states, None, None)
        return (h,)


def manual_dialled(tr, x, cond, token):
    """The same forward pass with token[i] added to block i's attn1 output on every token after the first frame."""
    h = nn.functional.avg_pool3d(x, (1, 2, 2)).flatten(2).transpose(1, 2)
    for i, block in enumerate(tr.blocks):
        a = block.attn1(h)
        a[:, PER_FRAME:] += token[i]
        h = h + block.gate * a + cond.mean()
    return h


def setup(seed=0):
    torch.manual_seed(seed)
    tr = FakeTransformer()
    token = torch.randn(LAYERS, DIM)
    x = torch.randn(1, DIM, FRAMES, H, W)
    cond, neg = torch.randn(1, 5, 7), torch.randn(1, 5, 7)
    return tr, token, x, cond, neg


def call(tr, x, ehs):
    return tr(hidden_states=x, timestep=None, encoder_hidden_states=ehs, return_dict=False)[0]


def test_guided_output_matches_the_reference_formula():
    tr, token, x, cond, neg = setup()
    with torch.no_grad():
        v_c, v_u = call(tr, x, cond), call(tr, x, neg)
        v_tok = manual_dialled(tr, x, cond, token)
        dial = TokenDial(tr, token)
        for s in (-3.0, 1.5):
            with dial.session(cond=cond, scale=s, guidance=G):
                v_c2, v_u2 = call(tr, x, cond), call(tr, x, neg)
            assert torch.allclose(v_u2, v_u)                      # the negative-prompt pass is untouched
            guided = v_u2 + G * (v_c2 - v_u2)                     # what WanPipeline then computes
            expected = v_u + G * (v_c - v_u) + s * (v_tok - v_c)  # TokenDial's rgb_cfg guidance
            assert torch.allclose(guided, expected, atol=1e-5)
            assert dial.extra_passes == 1


def test_first_latent_frame_gets_no_token():
    tr, token, x, cond, neg = setup(1)
    with torch.no_grad():
        v_c = call(tr, x, cond)
        dial = TokenDial(tr, token)
        with dial.session(cond=cond, scale=-4.0, guidance=G):
            v_c2 = call(tr, x, cond)
    assert torch.allclose(v_c2[:, :PER_FRAME], v_c[:, :PER_FRAME])
    assert not torch.allclose(v_c2[:, PER_FRAME:], v_c[:, PER_FRAME:])


def test_scale_zero_and_outside_a_session_change_nothing():
    tr, token, x, cond, neg = setup(2)
    with torch.no_grad():
        v_c = call(tr, x, cond)
        dial = TokenDial(tr, token)
        assert torch.equal(call(tr, x, cond), v_c)
        with dial.session(cond=cond, scale=0.0, guidance=G):
            assert torch.equal(call(tr, x, cond), v_c)
            assert dial.extra_passes == 0


def test_cond_detected_on_an_equal_copy_and_detach_restores_forward():
    tr, token, x, cond, neg = setup(3)
    with torch.no_grad():
        v_c = call(tr, x, cond)
        dial = TokenDial(tr, token)
        with dial.session(cond=cond.clone(), scale=2.0, guidance=G):
            call(tr, x, cond)
            assert dial.extra_passes == 1
        dial.detach()
        assert "forward" not in tr.__dict__
        with dial.session(cond=cond, scale=2.0, guidance=G):
            assert torch.equal(call(tr, x, cond), v_c)


def test_wrong_token_shape_is_refused():
    tr, token, x, cond, neg = setup(4)
    with pytest.raises(ValueError):
        TokenDial(tr, torch.zeros(LAYERS + 1, DIM))


def test_released_motion_slider_loads():
    from pathlib import Path

    from steer.tokendial import load_token

    path = Path(__file__).resolve().parents[1] / "third_party" / "tokendial" / "motion.safetensors"
    t = load_token(path)
    assert tuple(t.shape) == (30, 1536) and torch.isfinite(t).all()
