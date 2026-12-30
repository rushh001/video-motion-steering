# Video Motion Steering

Find the hidden "speed knob" inside a small open video model, and learn to turn it up or down without breaking the video.

**Status (30 Dec 2026):** the experiments are done and the paper draft is written ([paper/main.pdf](paper/main.pdf), ICML 2027 format). It rests on about 19,400 scored videos: 16,800 from Wan2.1 (1.3B and 14B) and 2,500 from CogVideoX-2B. What they show:

- **Speed is decided early.**
  - On Wan2.1 it is set on denoising steps 0–5 of 20.
  - Adding the knob works best in blocks 15–24, although the speed direction is easiest to read in blocks 3–9.
  - On CogVideoX-2B, steps 10–30% carry it too, and the block hardly matters.
  - One vector for all steps does as well as a separate vector per step.
- **Steering beats rewording the prompt.** At the same measured speed as "very fast" or "very slowly", the knob keeps the scene closer to the original video:
  - Wan2.1: LPIPS is 0.11–0.33 lower, at equal VBench quality. This holds on our prompts and on VBench prompts, at 17, 33 and 81 frames. The 81-frame clips use the 17-frame vector unchanged.
  - CogVideoX-2B: LPIPS is 0.07–0.11 lower when steps 10–30% are steered.
- **Steering also beats a learned slider, by a smaller margin.** TokenDial's released motion slider for Wan2.1-1.3B (third_party/tokendial), run in the same pipeline on the same held-out prompts:
  - It speeds up almost every video and rarely breaks one, but its range is narrower: 12 of 22 prompts reach +2 speed, against 21 with steering.
  - At the same speed, steering on steps 10–30% keeps the scene closer: LPIPS 0.04–0.07 lower at most targets at 17 frames, and 0.06–0.12 lower at 33 frames, the slider's training length.
- **The cap is a safety limiter, not a quality booster.** At the same speed it matches plain steering. When the knob is over-turned, it breaks far fewer videos: 39% instead of 95% on Wan2.1, and 27% instead of 68% on CogVideoX-2B.
- **Camera pan needs a different kind of vector.**
  - Wan2.1 ignores "pan left/right" in the prompt. The prompt-contrast vector changes how much moves, not which way.
  - A vector learned from which way the camera actually panned, with total motion held fixed (regression), sets the direction in 38–40 of 40 held-out cases. It also holds on Wan2.1-14B (37 of 40), on VBench prompts without camera words (39 of 40) and on 81-frame clips (10 of 10).
  - On CogVideoX-2B it sets the direction too (23 of 24 pairs at α 6), but only at strengths that also change the scene. The clean range there is narrow.
- **Other directions:**
  - Amount of subject motion steers well at any step, with LPIPS 0.24–0.26 lower than the prompt edit.
  - Forward camera motion and zoom were not usefully steerable at 17 frames.
- **Wan2.1-14B:** speed again acts mostly on the early steps, with 2–3× less change per unit α. Pan needs about 3× more push.

Still open: no human study. Details are in the [results log](docs/05_RESULTS_LOG.md). Commands are in [How to run](docs/04_HOW_TO_RUN.md).

---

## The idea in simple words

1. **Model.** We use a small open video model, Wan 2.1 (1.3B). You give it a sentence and it makes a short video. It fits on a free Kaggle T4 GPU.
2. **Opposite pairs.** We give it pairs of sentences that differ only in speed:
   - "a dog **sprinting** across a grassy field"
   - "a dog **walking slowly** across a grassy field"
3. **The knob.** For each sentence we record what happens inside the model. The average "fast" reading minus the average "slow" reading is the **speed direction**: the knob.
4. **Turning it.** While the model makes a video of a normal prompt ("a fox running through a snowy forest"), we add a bit of that direction inside the model. A little gives a faster fox; subtracting gives a slower one.
5. **Where and when.** The model has 30 layers and makes the video in 20 steps. We find which layers and steps give the most speed change with the least damage.
6. **Our one new idea: a safe limit.** Pushing the knob too far causes glitches (flicker, melting objects). We stop at the highest speed the model produces naturally, instead of pushing past it, and test whether that keeps videos cleaner at the same speed.
7. **Comparison.** We compare against writing "very fast" in the prompt and against older tricks, and measure everything with tools (optical flow for speed, consistency scores for glitches), not by eye.

## Purpose

The goal is not to make prettier videos than a good prompt does; a good prompt will probably still look better. The goal is **precise control**:

- **Any speed level.** A prompt gives a few levels ("slowly", "fast"); the knob gives any level in between, like a slider.
- **Same scene.** Changing the prompt often changes the dog, the field and the camera too. With the knob, the same prompt and seed should keep the scene and change only the speed.
- **Understanding.** A map of where motion lives inside a video model is useful for editing, safety and building better models.

## Why this is a real gap

Steering image models is now crowded, with about 10 papers in 2026 alone. Steering **motion** in video models is close to empty. As of October 2026 we found no published work on:

- continuous motion controls (speed, amount of motion, camera direction) built from contrastive steering vectors,
- a layer × step map for motion in Wan 1.3B,
- range-capped steering in any video or image model.

Details, sources and how sure we are are in [Evidence](docs/02_EVIDENCE.md).

## What's in this folder

| Path | What it is |
|---|---|
| [docs/01_PROPOSAL.md](docs/01_PROPOSAL.md) | The full research plan: questions, hypotheses, method, experiments, risks, timeline |
| [docs/02_EVIDENCE.md](docs/02_EVIDENCE.md) | Proof and backing: each claim the plan rests on, with its source and how well it is verified |
| [docs/03_RESOURCES.md](docs/03_RESOURCES.md) | Hardware, downloads, time and GPU-hour budget |
| [docs/04_HOW_TO_RUN.md](docs/04_HOW_TO_RUN.md) | Step-by-step commands for the laptop and Kaggle |
| [docs/05_RESULTS_LOG.md](docs/05_RESULTS_LOG.md) | What each run showed, with numbers and frames, newest first |
| [docs/REFERENCES.md](docs/REFERENCES.md) | Reading list with links |
| [paper/](paper/) | The paper draft (`main.tex`, `main.pdf`). `make_figures.py` and `make_tables.py` rebuild every figure and table from the results, and `check_style.py` checks the prose |
| `results/combined/` | The merged result files and analysis summaries behind the paper |
| `prompts/` | Prompt pairs for building the knob, and held-out test prompts |
| `configs/` | Experiment settings (screening, confirmation and so on) |
| `steer/` | The code |
| `tests/` | Unit tests for the steering maths and the video metrics |
| `kaggle/` | `push.py`, which starts each stage on Kaggle from the laptop and downloads the results |

## The code in one table

The easiest way to run everything is `kaggle/push.py`. It starts each stage below on Kaggle from the laptop and downloads the results (see [How to run](docs/04_HOW_TO_RUN.md)).

| Step | Command | Runs on |
|---|---|---|
| Encode all prompts once | `python -m steer.text_cache` | Kaggle CPU (`push.py run encode`), or the laptop |
| Measure speed and memory | `python -m steer.bench` | Kaggle T4 |
| Record inside readings | `python -m steer.collect` | Kaggle T4 |
| Build the knob, plus a quality map | `python -m steer.vectors` | Kaggle or laptop |
| Measure the natural range (for the safe limit) | `python -m steer.calibrate` | Kaggle T4 |
| Run the experiments | `python -m steer.sweep` | Kaggle T4 (one or two GPUs) |
| Record runs and build outcome-labelled vectors (pan) | `python -m steer.outcome record`, then `vectors` | Kaggle T4 |
| Score videos with VBench | `python -m steer.vbench_eval` | Kaggle T4 |
| Make the figures and summary | `python -m steer.analyze` | Laptop |
| Rebuild the paper's figures and tables | `python paper/make_figures.py`, `python paper/make_tables.py` | Laptop |

## Resources in one line

The laptop (32 GB RAM, no GPU) encodes the prompts and does all the analysis. Most Wan2.1 runs were made on A100 GPUs. The later runs (81-frame clips, VBench prompts and CogVideoX-2B) ran on Kaggle T4s, where a 17-frame Wan2.1-1.3B video takes about 2 minutes and a 25-frame CogVideoX-2B video about 3.4 minutes, scoring included. See [Resources](docs/03_RESOURCES.md).
