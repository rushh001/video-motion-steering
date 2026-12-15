"""SteeringController on a fake transformer that is called like WanPipeline calls Wan:
each denoising step runs the prompt (cond) pass first, then the negative-prompt (uncond) pass, with keyword args."""
from types import SimpleNamespace

import torch
from torch import nn

from steer.hooks import SteeringController

TOKENS, HEADS, HEAD_DIM, LAYERS, STEPS = 6, 2, 4, 3, 4
DIM = HEADS * HEAD_DIM


class FakeBlock(nn.Module):
    def __init__(self, k: float):
        super().__init__()
        self.k = k

    def forward(self, hidden_states, encoder_hidden_states, temb, rotary_emb):
        return hidden_states + self.k  # returns a plain tensor, like WanTransformerBlock


class FakeTransformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(num_attention_heads=HEADS, attention_head_dim=HEAD_DIM)
        self.blocks = nn.ModuleList(FakeBlock(float(i + 1)) for i in range(LAYERS))
        self.dummy = nn.Parameter(torch.zeros(1))

    def forward(self, hidden_states, timestep, encoder_hidden_states, attention_kwargs=None, return_dict=False):
        h = hidden_states
        for block in self.blocks:
            h = block(h, encoder_hidden_states, None, None)
        return (h,)


def run(tr, cond, neg, x):
    outs = []
    for _ in range(STEPS):
        a = tr(hidden_states=x, timestep=None, encoder_hidden_states=cond, return_dict=False)[0]
        b = tr(hidden_states=x, timestep=None, encoder_hidden_states=neg, return_dict=False)[0]
        outs.append((a, b))
    return outs


def setup():
    tr = FakeTransformer()
    ctrl = SteeringController(tr).attach()
    cond, neg = torch.randn(1, 5, 7), torch.randn(1, 5, 7)
    x = torch.randn(1, TOKENS, DIM)
    return tr, ctrl, cond, neg, x


def test_collect_records_block_means_on_cond_pass_every_step():
    tr, ctrl, cond, neg, x = setup()
    with ctrl.session("collect", cond=cond, num_steps=STEPS):
        run(tr, cond, neg, x)
        assert ctrl.steps_seen() == STEPS
        record = ctrl.record.clone()
    cumulative = 0.0
    for layer in range(LAYERS):
        cumulative += layer + 1
        expected = (x + cumulative).mean(dim=1)[0]
        for s in range(STEPS):
            assert torch.allclose(record[s, layer], expected, atol=1e-6)


def test_cond_detection_works_on_an_equal_copy():
    tr, ctrl, cond, neg, x = setup()
    with ctrl.session("collect", cond=cond.clone(), num_steps=STEPS):
        run(tr, cond, neg, x)
        assert ctrl.steps_seen() == STEPS


def test_steer_edits_only_the_chosen_site_and_branch():
    tr, ctrl, cond, neg, x = setup()
    plain = run(tr, cond, neg, x)
    vectors = torch.zeros(STEPS, LAYERS, DIM)
    v = torch.randn(DIM)
    vectors[2, 1] = v
    with ctrl.session("steer", cond=cond, num_steps=STEPS, vectors=vectors, method="add", alpha=2.0,
                      layers=[1], steps=[2]):
        steered = run(tr, cond, neg, x)
        assert ctrl.edits == 1 and ctrl.nonfinite == 0
    for s in range(STEPS):
        assert torch.allclose(steered[s][1], plain[s][1])                   # uncond pass never touched
        expected = plain[s][0] + (2.0 * v if s == 2 else 0.0)               # later blocks just add constants
        assert torch.allclose(steered[s][0], expected, atol=1e-5)


def test_shared_vectors_apply_at_every_chosen_step():
    tr, ctrl, cond, neg, x = setup()
    plain = run(tr, cond, neg, x)
    shared = torch.randn(LAYERS, DIM)
    with ctrl.session("steer", cond=cond, num_steps=STEPS, vectors=shared, method="add", alpha=1.0,
                      layers=[0], steps=[0, 1, 2, 3]):
        steered = run(tr, cond, neg, x)
    for s in range(STEPS):
        assert torch.allclose(steered[s][0], plain[s][0] + shared[0], atol=1e-5)


def test_hooks_are_inert_outside_a_session():
    tr, ctrl, cond, neg, x = setup()
    before = run(tr, cond, neg, x)
    with ctrl.session("steer", cond=cond, num_steps=STEPS, vectors=torch.ones(STEPS, LAYERS, DIM), method="add",
                      alpha=5.0, layers=[0, 1, 2], steps=range(STEPS)):
        run(tr, cond, neg, x)
    after = run(tr, cond, neg, x)
    assert all(torch.equal(a[0], b[0]) for a, b in zip(before, after))


def test_calibrate_samples_projections():
    tr, ctrl, cond, neg, x = setup()
    unit = torch.zeros(STEPS, LAYERS, DIM)
    unit[..., 0] = 1.0  # projection = first coordinate
    with ctrl.session("calibrate", cond=cond, num_steps=STEPS, unit=unit, tokens_per_site=TOKENS, seed=0):
        run(tr, cond, neg, x)
        samples = ctrl.samples.clone()
    expected = torch.sort(x[0, :, 0] + 1.0).values  # block 0 adds 1
    assert torch.allclose(torch.sort(samples[0, 0]).values, expected, atol=1e-6)


# --- CogVideoX layout: one call per step with both passes batched (row 0 uncond, row 1 cond); blocks return a pair

class FakeCogBlock(nn.Module):
    def __init__(self, k: float):
        super().__init__()
        self.k = k

    def forward(self, hidden_states, encoder_hidden_states, temb):
        return hidden_states + self.k, encoder_hidden_states


class FakeCogTransformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(num_attention_heads=HEADS, attention_head_dim=HEAD_DIM)
        self.transformer_blocks = nn.ModuleList(FakeCogBlock(float(i + 1)) for i in range(LAYERS))
        self.dummy = nn.Parameter(torch.zeros(1))

    def forward(self, hidden_states, encoder_hidden_states, timestep, return_dict=False):
        h, e = hidden_states, encoder_hidden_states
        for block in self.transformer_blocks:
            h, e = block(h, e, None)
        return (h,)


def run_cog(tr, text, x):
    return [tr(hidden_states=x, encoder_hidden_states=text, timestep=None, return_dict=False)[0] for _ in range(STEPS)]


def setup_cog():
    tr = FakeCogTransformer()
    ctrl = SteeringController(tr).attach()
    text = torch.randn(2, 5, 7)             # [negative prompt, prompt]
    x = torch.randn(2, TOKENS, DIM)         # the two rows differ, so mixing them up would show
    return tr, ctrl, text, x


def test_batched_collect_and_calibrate_read_the_cond_row():
    tr, ctrl, text, x = setup_cog()
    with ctrl.session("collect", cond=text[1:], num_steps=STEPS):
        run_cog(tr, text, x)
        assert ctrl.steps_seen() == STEPS
        record = ctrl.record.clone()
    assert torch.allclose(record[3, 1], (x[1] + 3.0).mean(dim=0), atol=1e-6)   # blocks 0 and 1 add 1 + 2
    unit = torch.zeros(STEPS, LAYERS, DIM)
    unit[..., 0] = 1.0
    with ctrl.session("calibrate", cond=text[1:], num_steps=STEPS, unit=unit, tokens_per_site=TOKENS, seed=0):
        run_cog(tr, text, x)
        samples = ctrl.samples.clone()
    assert torch.allclose(torch.sort(samples[0, 0]).values, torch.sort(x[1, :, 0] + 1.0).values, atol=1e-6)


def test_batched_steer_edits_only_the_chosen_rows():
    tr, ctrl, text, x = setup_cog()
    plain = run_cog(tr, text, x)
    vectors = torch.zeros(STEPS, LAYERS, DIM)
    v = torch.randn(DIM)
    vectors[2, 1] = v
    with ctrl.session("steer", cond=text[1:], num_steps=STEPS, vectors=vectors, method="add", alpha=2.0,
                      layers=[1], steps=[2]):
        steered = run_cog(tr, text, x)
        assert ctrl.edits == 1 and ctrl.nonfinite == 0
    for s in range(STEPS):
        assert torch.allclose(steered[s][0], plain[s][0])                                  # uncond row untouched
        assert torch.allclose(steered[s][1], plain[s][1] + (2.0 * v if s == 2 else 0.0), atol=1e-5)
    with ctrl.session("steer", cond=text[1:], num_steps=STEPS, vectors=vectors, method="add", alpha=2.0,
                      layers=[1], steps=[2], branches=("cond", "uncond")):
        both = run_cog(tr, text, x)
    assert torch.allclose(both[2], plain[2] + 2.0 * v, atol=1e-5)                          # both rows edited
