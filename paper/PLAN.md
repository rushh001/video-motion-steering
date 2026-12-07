# Paper plan

Working title: **Where, When and How Far: Steering Motion in Video Diffusion Transformers**

Written 8 Dec 2026. As of this date the Welldoc A100 is gone. Writing comes first, and any extra run the paper needs goes on the Kaggle T4 accounts (Wan2.1-1.3B only; the 14B does not fit a T4).

## 1. The story in five claims

| # | Claim | Evidence we have | Strength |
|---|---|---|---|
| C1 | **When matters more than where.** Speed is set on denoising steps 0–5 of 20 (peak 2–3), and steers best in middle-to-late blocks. Where the direction is easiest to *read* (blocks 3–9, step 0) is not where it is easiest to *steer* (blocks 15–24). One vector shared by all steps is as good as a vector per step. | Screening (2 seeds, r = 0.97), step map (8 prompts × 2 seeds), E4 shared vector (616 videos) | Strong |
| C2 | **Steering beats rewording at matched motion.** At the speed "very fast" or "very slowly" reaches, steering keeps the scene much closer (ΔLPIPS −0.11 to −0.19 at 17 frames, up to −0.34 at 33 frames), at equal VBench quality, and it moves speed in every video while the edits often fail ("very slowly" 20 of 43). | Confirmation, 22 held-out prompts × 2 seeds (2,095 videos), 33 frames (418), VBench (2,728) | Strong |
| C3 | **Range capping is a safety limiter, not a quality booster.** No better at matched motion, but when over-turned it breaks far fewer videos (all steps, α +1: 39% vs 95%) and keeps VBench quality higher. | Confirmation, 33 frames, VBench | Strong |
| C4 | **Steer what the model does, not what the prompt says.** The model ignores "pan left/right" and the prompt-contrast vector carries how much moves, not which way. A vector regressed on the measured camera pan, with total motion held fixed, steers pan direction in 38–40 of 40 held-out pairs (20 of 20 scenes) without adding motion. | Pan confirmation (2,520 videos), camera screening and pilot | Strong; most original |
| C5 | **Different motion attributes live at different times, and it carries to a 10× larger model.** Amount of subject motion steers at any step; speed only early. Forward camera motion and zoom are not steerable at 17 frames. On Wan2.1-14B pan holds in 17–19 of 20 scenes and the speed map repeats, with about 3× more push needed. | motion_confirm (744), dolly2, zoom, 14B (1,824) | Good; 14B speed is a pilot |

## 2. Outline (8 pages + appendix)

1. **Introduction.** Motion is the attribute prompts control worst; teaser figure; the five claims.
2. **Related work.** LLM steering (CAA, ActAdd, AxBench, capping); image-diffusion steering (SHIFT, CASteer, EquiSteer, AcT, KANSteer, SteeringDiffusion, CAT); video (LA-LQR, MUTE, STAS, EraseSAE, motion-in-timesteps); training-free motion and camera control. Updated from the Dec 2026 literature check.
3. **Method.** Block outputs of a video DiT; contrastive vectors per (step, block); α as the total push over a block group (α/k per block); step windows; add / norm-preserving / range-capped; outcome-labelled vectors (diff and within-scene regression with controls).
4. **Evaluation protocol.** Metrics (optical-flow motion, cam_dx, subject motion, warp error, LPIPS, DINO, CLIP, VBench); **matched-motion comparison** (interpolate each method at the motion the prompt edit reached, same prompt and seed); per-scene sign tests; "intact" rule; held-out prompts and seeds.
5. **Where and when (C1).**
6. **Steering vs prompting, and capping (C2, C3).**
7. **Beyond speed (C4, C5).**
8. **Limits.** Short clips; one model family; automatic metrics only; floor effect for slowing down; speed partly expressed as camera pan.
9. **Conclusion.**

Appendix: shared vs per-step vectors; full screening grids; 14B tables; VBench per dimension; prompts; compute; the smoke-test lesson (α split).

## 3. Figures and tables, from data we already have

| Item | Content | Source |
|---|---|---|
| Fig. 1 | Teaser: one prompt, unsteered / steering at three α / "very fast"; one pan scene at −α / 0 / +α | `results/a100/sweep/*/videos`, Kaggle confirm videos |
| Fig. 2 | Method diagram: block group, step window, add vs cap | drawn |
| Fig. 3 | Where and when: (a) vector readability per step × block, (b) Δmotion per block group × step window, (c) two-step step map | `vectors.pt` scores, `figures/screening`, step map CSV |
| Fig. 4 | Matched-motion comparison: motion vs LPIPS per prompt, steering curve vs prompt edit points | `figures/confirm` CSVs |
| Fig. 5 | Capping: broken rate and VBench vs α, add vs cap | confirm, VBench summary |
| Fig. 6 | Pan: per-scene +α vs −α cam_dx for regress / diff / prompt vector, plus frames | `figures/pan_*_confirm` |
| Tab. 1 | H3 numbers at 17 and 33 frames | results log 2 and 4 Nov |
| Tab. 2 | Cap vs add at the same α | results log 2 Nov |
| Tab. 3 | Pan vectors on 1.3B and 14B | results log 5 and 6 Nov |
| Tab. 4 | Attribute × step window summary (speed, amount, pan, dolly, zoom) | several runs |

All figures will be made by one script (`paper/make_figures.py`) from the CSVs, so numbers in the text and the plots cannot drift apart.

## 4. Extra runs, on Kaggle T4 (Wan2.1-1.3B)

Ranked by what a reviewer is most likely to ask for, per GPU-hour.

| # | Run | Why | Videos | T4 GPU-h (about 2.1 min per video on T4 x2) |
|---|---|---|---|---|
| K1 | **Free-form prompts.** 20 hand-written or VBench prompts not from our template: the C2 speed test and the C4 pan test | "Your prompts all come from one template" | about 640 | about 22 |
| K2 | **Both guidance passes.** Steer cond and uncond (`branches: [cond, uncond]`) at the confirmation places | The proposal planned it; a reviewer will ask why only the prompt pass | about 160 | about 6 |
| K3 | **Longer clips.** Benchmark 49 and 81 frames on a T4; then pan regression and the speed test at the longest length that fits | 17 frames is the biggest weakness | 200–300 | 15–40, set by the benchmark |
| K4 | **Second model family.** CogVideoX-2B (fp16, fits a T4): port the hooks, then speed recording, screening and a small confirmation | Needed for a main-track paper | about 1,500 | 60–100, plus a few days of code |
| K5 | **Small human study.** 10–20 people judge about 100 pairs: "which is faster?", "which keeps the scene?" | Every score is automatic today | none | none |

Four accounts give about 120 session-hours a week, and T4 x2 is charged once per session, so K1–K3 fit in one week of quota and K4 in one to two more.

## 5. Venue and timeline

From the 8 Dec 2026 check (details and sources in [RELATED_WORK_CHECK.md](RELATED_WORK_CHECK.md)):

- **Target: ICML 2027.** Abstract due **14 Jan 2027**, full paper **22 Jan 2027** (AoE). 8 pages plus appendix.
- **Fallbacks:**
  - ICLR 2027 workshops, about 1 Feb 2027;
  - ICCV 2027, about early March (not announced yet);
  - NeurIPS 2027, about early May (not announced yet).
- **Framing changes from the check:**
  - The pan result (C4) must be contrasted with Kneifl et al. (2610.03154). They steer object direction in image-to-video with simulator-labelled vectors and per-token SLERP, and report that a pooled vector fails. Ours is camera pan in text-to-video, from regression on measured flow with motion held fixed, and one pooled vector works.
  - "Read ≠ steer" and "motion is set early" agree with Li et al., THAW, REINS and the TTS speaking-rate paper. Present them as confirmation, with our full layer × step map as the new part.
  - "One shared vector is enough" is already shown for images (SHIFT v2), so it becomes a minor result in C1.
  - Capping (C3): the closest prior work is clamping in TTS (Verdini et al.) and the Assistant Axis. No range-capping in diffusion models was found.
  - Discuss THAW (motion gain in steps 0–2) against C5 (amount of motion steers at any step).
  - TokenDial (a trained speed slider on Wan 1.3B) is the baseline a reviewer is most likely to ask for. Check whether its code is out.

| When | What |
|---|---|
| 8–14 Dec | K1–K3 on Kaggle; figures script; method and protocol sections |
| 15–24 Dec | Results sections from K1–K3; related work after the OpenReview check; teaser figure |
| 26 Dec – 7 Jan | Full draft; appendix; TokenDial baseline if the code is out |
| 8–13 Jan | Revise; abstract registered by 14 Jan |
| 14–22 Jan | Final pass, checklist, submit |

## 6. Writing setup

- LaTeX sources in `paper/` (no TeX on the laptop: compile on Overleaf, or install Tectonic).
- Numbers come from the results log and the CSVs in `results/combined/vms_out`; every number in the text gets a source in a comment.
