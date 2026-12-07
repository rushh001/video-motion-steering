# Where, When and How Far: Steering Motion in Video Diffusion Transformers

Research proposal, version 1 (27 Oct 2026)

## Abstract

Open text-to-video models can be steered by editing their internal activations, but almost all published steering work on video targets safety or erasure. We study **continuous control of motion** in an open video diffusion transformer, Wan 2.1 T2V 1.3B:

- **Speed** (main study).
- **Amount of motion** and **camera direction** (secondary).

We build contrastive steering vectors (the difference between average activations for "fast" and "slow" prompts) at every block and denoising step. We then measure:

1. **Where and when:** which blocks and which steps control motion, producing a layer × step map.
2. **How far:** whether **range-capped steering** gives the same motion with fewer temporal artifacts than plain addition or norm-preserving addition. Range-capped steering stops each token's push at the edge of the range the model produces naturally.
3. **Compared with prompting:** how steering compares with prompt edits and text-embedding steering on precision, scene preservation and quality.

All comparisons are made at matched amounts of motion, because consistency metrics get worse whenever motion increases. The study is designed for a single free Kaggle T4 GPU.

## 1. Purpose

A prompt gives coarse control of motion ("slowly", "very fast"). Changing those words also tends to change other things: the subject, the background, the composition. Steering inside the model could offer:

- **Fine, continuous control.** The strength α is a real number, not a handful of words.
- **Scene preservation.** Same prompt and same seed, only the motion changes.
- **Robustness.** It acts even when the model ignores motion words.
- **Insight.** A map of where motion is decided inside a video model.

We do **not** expect steering to beat a good prompt on visual quality. In LLMs, prompting beats steering on concept-steering benchmarks (AxBench, ICML 2025). The study is designed so that "prompting wins on quality, steering wins on control" is a publishable, honest outcome.

## 2. Background in brief

- **Activation steering.** Add a direction v to a model's hidden activations h at some layer: h′ = h + α·v. In the CAA recipe, v is the mean activation for prompts with a property minus the mean for prompts without it. See [Evidence §A](02_EVIDENCE.md#a-steering-in-language-models).
- **Video diffusion transformers.** Wan 2.1 1.3B:
  - Turns a short video into a grid of latent tokens and refines them over about 20–50 denoising steps.
  - Each step runs 30 transformer blocks that read the prompt through cross-attention.
  - With classifier-free guidance, each step runs the model twice, once with the prompt and once with a negative prompt.
  - We read and edit the output of each block.
- **Motion is decided early.** A 2025 study found motion settles in the first 5–30% of denoising steps (model dependent). Appearance details come later.

## 3. What exists and the gap

Image steering is crowded in 2026 (SHIFT, CASteer, EquiSteer, RASteer, KANSteer, SteeringDiffusion, AcT, LinEAS and others). Video steering is thin:

| Work | What it does | Why it does not answer our questions |
|---|---|---|
| LA-LQR (Jun 2026) | Feedback-controlled steering of Wan 14B and HunyuanVideo for safety and colour | No motion attributes, no plain CAA baseline, about 90 H100-hours |
| MUTE (Sep 2026) | Erases motion concepts ("kick") in Wan 1.3B | Erasure, not continuous control |
| STAS (Mar 2026) | Steers "massive activation" dimensions in Wan 1.3B for coherence | Not attribute control |
| EraseSAE (ECCV 2026) | Sparse-autoencoder erasure in HunyuanVideo and CogVideoX | Erasure, different method |
| Motion-in-timesteps (2025) | Measures which steps carry motion | Analysis only, no steering |

**The gap.** As of 27 Oct 2026 we found no work that:

1. Uses contrastive steering vectors for continuous motion attributes (speed, amount of motion, camera direction).
2. Maps which blocks and steps control motion in Wan 1.3B.
3. Compares steering methods at a **matched amount of motion**.
4. Tests **range-capped** steering in any image or video diffusion model. Neighbouring ideas exist: AcT clips to an observed range per neuron; CASteer and EquiSteer gate and preserve norms. Capping as such was proposed for LLMs in Anthropic's Assistant Axis, January 2026.

The search log and the evidence for each claim are in [02_EVIDENCE.md](02_EVIDENCE.md).

## 4. Research questions and hypotheses

**RQ1, where and when.** Which blocks and denoising steps of Wan 1.3B carry a steerable speed direction?

- **H1.** Speed is steerable mainly in the early steps (the first 10–30%) and the early-to-middle blocks. Late steps change appearance more than motion.
- **H4.** A single time-independent vector (SHIFT's finding for Flux images) works worse for motion than step-specific vectors.

**RQ2, how far.** At equal motion, do bounded edits cause fewer temporal artifacts than plain addition?

- **H2.** At matched optical-flow magnitude, range-capped steering gives lower warping error and less identity drift than plain addition. Norm-preserving addition falls in between.

**RQ3, steering compared with prompting.** How does steering compare with prompt edits and text-embedding steering?

- **H3.** Steering gives a smooth, monotonic relation between α and speed and preserves the scene better (lower LPIPS against the unsteered video with the same seed). Prompt edits give higher visual quality but only a few levels of speed.

**RQ4 (secondary).** Do the answers carry over to amount of motion and camera direction?

## 5. Method

### 5.1 Model and settings

- **Model:** Wan 2.1 T2V 1.3B, loaded with Hugging Face diffusers (`WanPipeline`).
  - 30 blocks, hidden size 1,536, umT5 text features of size 4,096 through cross-attention. These figures were checked against the model's `config.json`.
- **Precision:** the transformer runs in fp16, because the T4 has no native bf16. The VAE runs in fp32. Text embeddings are computed once on the laptop and cached, so the 22.7 GB text encoder never loads on the GPU.
- **Main settings:**
  - 480 × 832, 17 frames (5 latent frames, about 1 s at 16 fps), 20 UniPC steps, flow shift 3.0, guidance 5.0.
  - A confirmation check runs at 33 frames.
- **Negative prompt:** Wan's usual English negative prompt with its motion words ("static", "still picture", "walking backwards") removed, so it does not push every video toward motion. The text is in `configs/default.yaml`.

### 5.2 Building the steering vectors

1. **Prompt pairs:** 60 pairs (30 subjects × 2 places) that differ only in the speed phrase, e.g. "a horse **galloping at full speed** across a meadow" / "a horse **walking slowly** across a meadow". Both prompts in a pair use the same seed, so the starting noise is identical.
2. **Recording:** a hook on each block records the mean over all video tokens of the block output, on the prompt (conditional) pass, at every step. This gives one 1,536-number vector per (step, block), stored for every prompt and seed (2 seeds).
3. **The vector:** v(s, l) = mean over training pairs of [reading(fast) − reading(slow)]. 20% of pairs are held out.
4. **Quality map** (an RQ1 result in its own right), for each (step, block):
   - |v|;
   - consistency: the mean cosine between each pair's difference and v;
   - held-out pair accuracy: how often a held-out fast prompt projects higher on v than its slow twin.

### 5.3 The interventions

At each selected (step s, block l), on every video token h, with u = v / |v|:

| Method | Formula | Note |
|---|---|---|
| Add | h′ = h + α·v | Plain CAA |
| Norm-preserving | h″ = h + α·v; h′ = h″ · \|h\| / \|h″\| | EquiSteer-style |
| **Range-capped** (new) | p = h·u; for α > 0, p′ = max(p, min(p + α\|v\|, hi)); h′ = h + (p′ − p)·u | Never pushes past the natural range, never pushes backwards |

- For α < 0 the capped method mirrors this with lo: p′ = min(p, max(p + α\|v\|, lo)).
- **α is the total push over a block group.** Each of the group's k blocks gets α/k. Each block's output already carries what earlier blocks added, so applying the full α at k blocks pushes about k·α. With the split, α = 1 is about one natural fast-minus-slow difference for any group size. Finding (smoke test, 29 Oct 2026): the full α = ±2 at each of 5 or 15 blocks on all 20 steps turned every video into noise texture (DINO similarity to the unsteered video about 0.02).
- **Calibration:** hi(s, l) is the 95th percentile of h·u over tokens in natural generations of fast prompts. lo(s, l) is the 5th percentile for slow prompts. Each is measured on 20 prompts, with 512 sampled tokens per step and block.
- By default only the conditional pass is steered. Guidance then amplifies the change by about the guidance scale. Steering both passes is a configurable check.
- **Shared mode (H4):** one vector per block, averaged over steps, applied at every chosen step.

### 5.4 Baselines

| Baseline | What it is |
|---|---|
| Prompt edit | The same scene with "very fast" or "very slowly" inserted, same seed |
| Text-embedding steering | Add α·d to the valid prompt tokens, where d is the mean text-feature difference between fast and slow prompts (in the spirit of the "Slider" baseline used by LA-LQR) |
| Unsteered video | The neutral prompt with α = 0, used as the reference for preservation and motion deltas |
| Temporal RoPE scaling | MUTE showed it makes Wan videos static. Planned as an extension; not in the first code version |

### 5.5 Metrics

| Quantity | Metric | Tool |
|---|---|---|
| Motion | Mean optical-flow length as % of frame width per frame; also motion after removing camera motion (median flow), and camera flow (dx, dy) | RAFT (torchvision) |
| Temporal artifacts | Warping error: L1 between each frame and the next frame warped back by flow, with occluded pixels masked by a forward-backward check | RAFT plus our code |
| Scene preservation | LPIPS (first frame and mean over 8 frames) and DINOv2 cosine against the unsteered same-seed video | lpips, DINOv2-small |
| Prompt alignment | CLIP score of frames against the neutral prompt | CLIP ViT-B/32 |
| Confirmation | VBench subject consistency, background consistency, motion smoothness, dynamic degree, aesthetic and imaging quality | VBench (custom-video mode) |

**Matched-motion rule.** Every quality and artifact comparison is made at equal motion: binned by motion, or as curves of artifact against motion. VBench and flow-based scores get worse as motion grows, so comparisons at unequal motion are unfair.

## 6. Experiments

| ID | What | Size (estimated) | GPU-hours (estimate) |
|---|---|---|---|
| E0 | Benchmark: real seconds per clip and peak memory on the T4 | 2 clips | 0.2 |
| E1 | Record activations and build vectors and the quality map | 60 pairs × 2 sides × 2 seeds = 240 runs, without decoding | 3–4 |
| E1b | Calibrate natural ranges | 40 runs, without decoding | 0.5–1 |
| E2 | Screening: plain add, 6 block groups × 5 step windows × 3 α, on 8 prompts | about 730 clips | about 12 |
| E3 | Confirmation: best 2 configurations × {add, norm, cap} × 7 α, on 20 prompts × 2 seeds | about 1,700 clips | about 28 |
| E4 | Shared vs per-step vectors (H4) | about 400 clips | about 7 |
| E5 | Baselines: prompt edits and text-embedding steering | about 300 clips | about 5 |
| E6 | Camera direction and amount of motion (collection plus small screening) | about 900 runs | about 12 |
| E7 | 33-frame check and VBench on a subset | about 250 clips | about 8 |

Total: an estimated 75 GPU-hours. All timings are estimates until E0 measures them; E0 rescales this table. See [03_RESOURCES.md](03_RESOURCES.md).

## 7. Analysis plan

- **Units:** a (prompt, seed) pair is one unit. Report means with 95% bootstrap confidence intervals over units, using 1,000 resamples.
- **RQ1:** heat maps of Δmotion (steered minus unsteered, same seed) by block group × step window, alongside the quality map from §5.2. Success: a clear region where |Δmotion| is large and preservation stays high.
- **RQ2:**
  - Curves of warping error against motion for add, norm and cap. Compare in motion bins, using paired differences where the same prompt and seed reach a similar motion.
  - Success: capped steering has lower artifacts in the bins where both methods reach the motion.
- **RQ3:**
  - Dose-response curves (α against motion) with Spearman correlation.
  - Preservation (LPIPS) at matched Δmotion, compared with prompt edits.
  - Quality (CLIP, VBench) for each method.
- **Negative results** are reported. A null result is still informative: for example, no linear speed direction, or capping that does not help.

## 8. Risks and what we do about them

| Risk | Mitigation |
|---|---|
| Speed is not one linear direction | Report the quality map. Try per-frame vectors or learned maps (LinEAS-style) as follow-up |
| Camera motion contaminates subject-speed measurements | Report motion with camera motion removed (median flow subtracted) |
| fp16 overflow on the T4 | The code counts non-finite values per edit. Wan 1.3B is reported to run well in fp16 |
| Steering only the conditional pass interacts with guidance | Settle early with a both-passes check on the best configuration |
| Kaggle quota or time limits | All scripts resume where they stopped; the sweep can be split across 2 GPUs |
| Being scooped | Re-check arXiv before writing; post a preprint early |
| Distilled 4-step Wan variants distort motion | Use them only for pilots, never for headline numbers |

## 9. Timeline (part-time, about 10 weeks)

| Week | Work |
|---|---|
| 1 | Read the must-read papers; set up the laptop; encode prompts; E0 benchmark |
| 2 | E1 and E1b; inspect the quality map |
| 3–4 | E2 screening; choose configurations |
| 5–6 | E3 confirmation and E5 baselines |
| 7 | E4 and E6 |
| 8 | E7 and VBench; all figures |
| 9–10 | Write-up (workshop paper or arXiv preprint); clean code release |

## 10. Deliverables

- A layer × step map of motion control in Wan 1.3B.
- Evidence for or against range-capped steering at matched motion.
- An honest comparison with prompting.
- An open, T4-runnable code base.
- A short paper, aimed first at an interpretability or generative-models workshop.

## 11. Ethics

Motion attributes are harmless. We use only neutral prompts, release code and vectors, and do not generate people-centric or harmful content.
