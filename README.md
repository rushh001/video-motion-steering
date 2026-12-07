# Video Motion Steering

Find the hidden "speed knob" inside a small open video model, and learn to turn it up or down without breaking the video.

**Status (6 Nov 2026):** the planned Wan2.1-1.3B experiments are done (about 12,400 videos in the screening and confirmation sweeps), and the first Wan2.1-14B runs are in. What they show:

- **Steering beats rewording the prompt.** At the same speed as "very fast" or "very slowly", the knob keeps the scene much closer to the original video:
  - LPIPS is 0.11–0.19 lower at 17 frames and 0.15–0.34 lower at 33 frames;
  - VBench quality is equal.
- **Speed is decided early.** It is set on denoising steps 0–5 (peak at steps 2–3), in blocks 15–19. The screening replicates across seeds (r = 0.97).
- **One vector for all steps is enough.** It does as well as a separate vector per step, or slightly better.
- **The cap is a safety limiter, not a quality booster.** At the same speed it matches plain steering. When the knob is over-turned, it breaks far fewer videos and keeps VBench quality higher.
- **Other directions:**
  - **Amount of subject motion:** confirmed (24 videos per setting): steers well at any step, and keeps the scene much closer than the prompt edit (LPIPS 0.24 lower).
  - **Camera pan direction:** confirmed (20 held-out scenes × 2 seeds).
    - The model ignores "pan left/right" in the prompt.
    - The prompt-contrast vector does not steer it either; it changes how much moves, not which way.
    - A vector learned from which way the camera actually panned does steer it, with total motion held fixed (regression). On steps 10–30% at α 0.5, +α pans further than −α in 38–39 of 40 videos, and 95% stay intact.
  - **Camera moving forward, zoom:** not usefully steerable at 17 frames.
- **Wan2.1-14B (6 Nov 2026, 1,824 videos):** both knobs carry over to the 10× larger model.
  - Pan direction holds in 17–19 of 20 held-out scenes. 88–98% of videos stay intact even at α 1.5, and total motion does not change.
  - Speed again acts mostly on the early steps.
  - The 14B needs about 3× more push for the same effect.

Next: on Wan2.1-14B, pan at α 2–4 and the speed confirmation (steering vs rewording vs cap); then 81-frame clips (pan, zoom and forward motion again) and a second model family on the A100. Details are in the [results log](docs/05_RESULTS_LOG.md); commands are in [How to run](docs/04_HOW_TO_RUN.md).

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
| `prompts/` | Prompt pairs for building the knob, and held-out test prompts |
| `configs/` | Experiment settings (screening, confirmation and so on) |
| `steer/` | The code |
| `tests/` | Unit tests for the steering maths and the video metrics |
| `kaggle/` | A ready-to-paste Kaggle notebook script |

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
| Make the figures and summary | `python -m steer.analyze` | Laptop |

## Resources in one line

Your laptop (32 GB RAM, no GPU) encodes the prompts once and does the analysis. A Kaggle T4 does all the video generation, about 120 GPU-hours in total (the full plan from 31 Oct 2026, nothing trimmed for quota), about 4 weeks of Kaggle quota. See [Resources](docs/03_RESOURCES.md).
