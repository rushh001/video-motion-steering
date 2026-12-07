# Resources needed

## Hardware and what each machine does

| Machine | Spec | Used for |
|---|---|---|
| Your laptop | 32 GB RAM, no GPU | Encoding all prompts once with the 22.7 GB text encoder (in bf16, about 12 GB RAM); analysis and figures; reading |
| Kaggle notebook | NVIDIA T4, 16 GB, or T4 x2 | Every video generation: recording activations, calibration, sweeps, metrics |

**Update:** prompt encoding can also run on a free Kaggle **CPU** machine (`kaggle/push.py run encode`). That uses no GPU quota and saves the laptop the 22.7 GB download. Kaggle's disk space for that download is not checked; if it fails, encode on the laptop instead.

**Why the split:** the text encoder is as big as everything else combined. Running it once on the laptop means Kaggle only downloads and runs the 6.2 GB video model, which fits comfortably on a T4:

- transformer in fp16: about 2.9 GB;
- VAE in fp32: about 0.5 GB;
- metric models: about 1.5 GB;
- activations for the work itself.

## Downloads

Sizes are checked from the Hugging Face file listing for `Wan-AI/Wan2.1-T2V-1.3B-Diffusers`.

| Component | Size | Where it is downloaded |
|---|---|---|
| Text encoder (umT5-XXL) | 22.7 GB | Laptop only, once |
| Tokenizer | about 20 MB | Laptop |
| Transformer (1.3B) | 5.7 GB | Kaggle, each session (or attach it as a Kaggle dataset) |
| VAE | 0.5 GB | Kaggle |
| RAFT-small, LPIPS (AlexNet), DINOv2-small, CLIP ViT-B/32 | well under 1 GB together | Kaggle |
| Python packages | about 1 GB | Both (torch is preinstalled on Kaggle) |

The model is Apache 2.0 and public, so no Hugging Face token is needed.

## Disk

| Item | Size (estimate) |
|---|---|
| Cached text embeddings for about 400 prompts (float32, real tokens only) | about 150–200 MB |
| Recorded activations: 240 runs × 3.7 MB | about 0.9 GB per attribute |
| Calibration samples | about 50 MB per attribute |
| Videos (17 frames, 480p, mp4) | under 1 MB each; about 4,000 clips is about 2–4 GB |
| Laptop free space for the text-encoder download | at least 30 GB |

Kaggle's `/kaggle/working` is about 20 GB per notebook. That is enough, but save a notebook version after each stage so nothing is lost.

## Time and GPU budget

### Plan from 31 Oct 2026: results first, quota second

More GPU time is available, so nothing is trimmed to save quota. Hours are measured on T4 x2 (about 2.1 min per video, scoring included).

| Run | What it adds | Videos | GPU-hours |
|---|---|---|---|
| Confirmation, E3 + E5 (`confirm.yaml`) | Plain vs norm-preserving vs capped at 2 places, 7 strengths, 22 fresh prompts × 2 seeds, plus the prompt and text baselines | 2,112 | about 37 (the first 9 ran on 31 Oct) |
| Shared vector, E4 (`shared_vector.yaml`) | One vector per block vs one per step, same prompts and strengths | 660 | about 12 |
| Step map, H1 in detail (`stepmap.yaml`) | Blocks 15–19 steered two steps at a time, 8 prompts × 2 seeds | 496 | about 9 |
| Screening seed 1 (`screening.yaml`) | A second seed for the block × step map | 728 | about 13 |
| Camera and amount of motion, E6 | Do other motion knobs behave the same way? Recording, calibration and screening for each | about 1,000 each | about 18 each |
| 33 frames and VBench, E7 | Longer videos and standard quality scores | to be sized after E3 | about 15 |
| **Total** | | | **about 120** |

At 30 quota-hours a week this is about 4 weeks. Two kernels can run at once on one account; that halves the waiting but not the quota.

**Measured on 28 Oct 2026 (Kaggle T4, E0):**

| Setting | Measured |
|---|---|
| 832×480, 17 frames, 20 steps, guidance 5, without decode | **98 s per video** |
| Same, with decode | **118 s per video** |
| Peak GPU memory | **10.5 GB** (fits a 16 GB T4) |
| Prompt encoding on a Kaggle CPU | 7.8 s per prompt; 451 prompts in about 63 min |

Projected GPU-hours on one T4, from the benchmark (metrics not included):

| Stage | Size | GPU-hours on one T4 |
|---|---|---|
| Collect | 240 runs | 6.5 |
| Calibrate | 40 runs | 1.1 |
| Screening | 728 videos | 23.9 |
| Confirm | 1,920 videos | 63.1 |
| Shared vector | 840 videos | 27.6 |

This is about 2× the earlier estimate. With T4 x2, wall-clock time halves. Confirm and shared-vector will be trimmed (fewer alphas and prompts) once screening shows where to look.

**The earlier estimates are kept below for reference.** `python -m steer.bench` prints real seconds per clip; multiply by the clip counts below.

Assumptions: about 1 min per decoded clip at 480 × 832, 17 frames, 20 steps; about 0.8 min without decoding; about 2–3 min at 33 frames.

| Experiment | Clips or runs | GPU-hours (estimate) |
|---|---|---|
| E0 benchmark | 2 | 0.2 |
| E1 recording (speed) | 240 runs, no decode | 3–4 |
| E1b calibration | 40 runs, no decode | 0.5–1 |
| E2 screening | about 730 clips | about 12 |
| E3 confirmation | about 1,700 clips | about 28 |
| E4 shared vs per-step | about 400 clips | about 7 |
| E5 baselines | about 300 clips | about 5 |
| E6 camera and amount of motion | about 900 runs and clips | about 12 |
| E7 33-frame check and VBench | about 250 clips plus scoring | about 8 |
| **Total** | | **about 75** |

Kaggle reportedly gives about 30 GPU-hours a week (check your account). The plan therefore needs roughly 3 weeks of quota, spread over the 8–10 week timeline. With **T4 x2**, run two sweep shards in parallel (`--shard 0/2` on `cuda:0` and `--shard 1/2` on `cuda:1`) to halve wall-clock time. **Checked 28 Oct 2026:** T4 x2 is charged once per session, not per GPU. The collect stage ran 3 h 36 min on two GPUs and the quota dropped by 3 h 44 min. So two GPUs halve both the waiting and the quota per video.

**Laptop time (estimate):**

- One-time text-encoder download: about 23 GB, depending on your connection.
- Encoding about 400 short prompts on CPU: roughly 1–3 hours.
- Analysis: minutes.

## Software

| Where | Packages |
|---|---|
| Kaggle | `requirements.txt`: diffusers ≥ 0.33 (Wan support), transformers, accelerate, ftfy, pyyaml, pandas, matplotlib, imageio, imageio-ffmpeg, lpips; torch and torchvision are preinstalled |
| Laptop | `requirements-laptop.txt`: torch (CPU), transformers, sentencepiece, ftfy, pyyaml, pandas, matplotlib |
| Python | Kaggle's default (3.10 or 3.11). On the laptop use **Python 3.12**: you have it installed, and torch may not support your default 3.15 yet |
| VBench (E7 only) | `pip install vbench`; follow its README for custom videos |

## Accounts

| Account | Why |
|---|---|
| Kaggle (phone-verified) | GPU and internet access in notebooks |
| GitHub (optional) | Clone the code into Kaggle easily; your rushh001 SSH key is already set up on this laptop |
| Hugging Face | Not needed for downloads; optional for sharing vectors later |

## Cost

Free with Kaggle's quota. If the quota runs out, a rented 24 GB GPU billed by the hour would finish the rest faster. Not needed for the plan as written.
