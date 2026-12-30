# Results log

What each run showed, newest first. Numbers are from single runs on 1–2 prompts and one seed unless stated: treat them as pilot evidence, not results.

Metric reminder:
- **motion:** optical flow, in % of frame width per frame.
- **cam_dx:** camera pan.
- **motion_obj:** motion with the camera removed.
- **warp_err:** temporal glitches.
- **lpips_mean / dino_cos:** similarity to the unsteered video with the same seed. For LPIPS lower is closer; for DINO 1 is identical.
- **clip:** match to the prompt.

## 30 Dec 2026: TokenDial held-out comparison: steering on steps 10–30% keeps the scene closer than the learned slider at matched speed, and has the wider range; the slider is reliable and rarely breaks videos (kernels `vms-td-confirm-a/b/c`, `vms-td-long33-a/b/c`, accounts 2–4)

**Design.** `configs/confirm_tokendial.yaml` (17 frames, prompts 8–29 × seeds 0–1) and `configs/long33_tokendial.yaml` (33 frames, prompts 8–29 × seed 0). Released slider, α = −rgb_cfg_scale ∈ {±1, ±2, ±4, ±8, +12, +16}. Same experiment names as confirm and long33, so the reference videos are shared with steering and the prompt edits.
- All six kernels ended ok on 29 Dec; fetched 30 Dec (my poll had died). 440 + 220 rows, 0 duplicates, no non-finite values.
- Merged into `results/combined/vms_out/sweep/confirm` and `long33`; the dose sweeps went to `sweep/tokendial_dose*`. `steer.analyze` rerun on both; the confirm summary only gains slider rows and the `text_emb − add` pairs.
- Tables `paper/tables/tokendial_{strength,matched,edit}.tex`, made by `paper/make_tables.py`.

**By strength.** At 17 frames the slider moves speed the intended way in 42–44 of 44 videos at every positive strength, and in 39–41 of 44 when slowing. Broken: 0% up to +4, 2% at +8 and +12, 14% at +16. Median speed ratio 0.45 (−8) to 3.64 (+16). At 33 frames: 22/22 at every positive strength, ratio 0.27 to 7.78, broken 9% / 23% / 59% at +8 / +12 / +16. CLIP stays at 31.4–31.5 (unsteered 31.3 and 30.9).

**Range.** Prompts reaching the unsteered motion +2: 12 of 22 with the slider against 21 with steering on steps 10–30% (17 frames); 18 against 22 at 33 frames.

**Slider minus steering at matched motion** (ΔLPIPS, 95% interval over prompts):

| | +0.5 | +1 | +2 | +4 | −25% | −50% |
|---|---|---|---|---|---|---|
| 17 f, vs steps 10–30% | +0.035 | +0.066 | +0.037 | +0.008 (n.s., n = 5) | +0.044 | −0.002 (n.s.) |
| 17 f, vs all steps | +0.098 | +0.125 | +0.103 | +0.057 | +0.051 | −0.016 (n.s.) |
| 33 f, vs steps 10–30% | +0.118 | +0.096 | +0.083 | +0.062 | +0.082 | +0.065 |
| 33 f, vs all steps | +0.304 | +0.332 | +0.342 | +0.304 | +0.102 | +0.010 (n.s.) |

- At 33 frames the slider has lower warping error than steering on steps 10–30% when speeding up (−0.005 to −0.008). At 17 frames it is slightly higher (+0.002 to +0.006).

**Against the prompt edits at the edit's own speed** (ΔLPIPS): at 17 frames the slider gives −0.109 against "very fast" (n = 15) and −0.140 against "very slowly" (n = 14), about the same as steering on steps 10–30% (−0.106, −0.131). At 33 frames it gives −0.073 and −0.100, against −0.148 and −0.212 for steering.

**Conclusion.** The learned slider is a real baseline: it is reliable and stays intact over most of its range. Steering still keeps the scene closer at matched speed, by a smaller margin than over the prompt edits, and reaches higher speeds. Caveat: the slider ran with our sampler (20 UniPC steps, flow shift 3, 480×832) instead of its own (50 steps, trained at 384×672 on 33 frames). Paper: Section 6 paragraph "Other baselines", Appendix E "TokenDial Baseline", Related Work and Limitations updated, TODO removed; count now 19,380 videos (16,838 Wan2.1, 2,542 CogVideoX-2B).

## 29 Dec 2026: TokenDial dose test: the released motion slider runs in our pipeline; graded at 33 frames, one-sided on one prompt at 17 frames (kernel `vms-tokendial-dose`, account 2)

**Design.** `configs/tokendial_dose.yaml` (17 frames) and `configs/tokendial_dose_f33.yaml` (33 frames).
- TokenDial's `motion.safetensors` (third_party/tokendial) through `steer/tokendial.py`, α = −rgb_cfg_scale, so + = faster.
- Screening prompts 0–1, seed 0, α ±1/2/4/8. 36 videos.
- The 6 unit tests passed on the T4. The unsteered videos match the screening run exactly (motion 1.780 and 0.425), so the port leaves the plain pipeline untouched.

**Motion** (% frame width per frame):

| | −8 | −4 | −2 | −1 | 0 | +1 | +2 | +4 | +8 |
|---|---|---|---|---|---|---|---|---|---|
| 17 f, prompt 00 | 0.24 | 0.57 | 1.28 | 1.70 | 1.78 | 2.44 | 2.46 | 2.48 | 3.62 |
| 17 f, prompt 01 | 0.12 | 0.32 | 0.41 | 0.42 | 0.43 | 0.43 | 0.41 | 0.34 | 0.31 |
| 33 f, prompt 00 | 0.04 | 0.06 | 0.07 | 0.09 | 0.12 | 0.20 | 0.24 | 0.28 | 0.56 |
| 33 f, prompt 01 | 0.09 | 0.23 | 0.32 | 0.35 | 0.53 | 0.55 | 0.82 | 1.12 | 2.14 |

- Nothing broke: DINO ≥ 0.73 everywhere and warp error ≤ 1.8× the unsteered video.
- LPIPS to the unsteered video is already 0.14–0.24 at ±1 and 0.24–0.49 at ±8 (17 f prompt 01: 0.01–0.24).
- Slowing works in all four cases. Speeding up fails at 17 frames on prompt 01 (flat, then falling).
- Against steering (add, blocks 15–19, steps 10–30%) on the same prompts in `screening`:
  - prompt 00: slider +8 gives 3.62 (LPIPS 0.38, DINO 0.90), steering +0.5 gives 3.67 (0.42, 0.86); slider −8 gives 0.24 (0.49), steering −0.5 gives 0.32 (0.49);
  - prompt 01: slider −8 gives 0.12 (0.24), steering −0.5 gives 0.11 (0.28); steering +1 reaches 3.31, the slider never passes 0.43.
- Cost: 173 s a video at 17 frames (unsteered 126 s) and 436 s at 33 frames (327 s), from the extra transformer pass per step.

**Decision.** Held-out strengths −8, −4, −2, −1, +1, +2, +4, +8, +12, +16.
- The "fast" prompt edit speeds the held-out videos up by a median 1.7× at 17 frames and 3.8× at 33 frames, and +8 reached only 1–2× at 17 frames, hence +12 and +16.
- `configs/confirm_tokendial.yaml` (440 videos) and `configs/long33_tokendial.yaml` (220) keep the experiment names confirm and long33, so their reference videos count as done.
- Six kernels started 29 Dec: `vms-td-long33-a/b` (account 2), `vms-td-confirm-b/c` (account 3), `vms-td-long33-c` and `vms-td-confirm-a` (account 4).

## 29 Dec 2026: CogVideoX-2B pan held-out test: steering sets the direction (23 of 24 pairs at ±6) but only at strengths that change the scene; the prompt's direction words barely work (kernels `vms-cogx-pan-confirm-a…d`, accounts 3 and 4)

**Design.** `configs/cogx_pan_reg_confirm.yaml`: scenes 8–19 × 2 seeds, 216 videos.
- Regression vector, blocks 15–19, steps 10–30%, add, α ±2/4/6.
- Prompt edits "… to the left" and "… to the right".
- Scenes 0–1 went to the dose test and 2–7 to the screen, so no test scene chose anything.

The kernels ended ok on 23 Dec. They were fetched 29 Dec (the local poll had died). 216 rows, 0 duplicates, no non-finite values.

**Unsteered.** 18 pan left, 5 right and 1 near zero. Median |cam_dx| is 1.94 and CLIP is 30.9.

**Results.** Columns follow `paper/tables/cogx_pan_test.tex`, made by `paper/make_tables.py`.
- "Pairs" counts pairs where cam_dx at +α is above cam_dx at −α.
- "Turned" counts videos whose clear pan flipped direction.
- Broken and CLIP are given as +α / −α.

| | Pairs | Scenes | Median diff. | Turned | Broken | CLIP |
|---|---|---|---|---|---|---|
| ±2 | 21/24 (p = 2.8e-4) | 11/12 | 0.31 | 1/23 | 4% / 8% | 29.9 / 30.4 |
| ±4 | 22/24 (p = 3.6e-5) | 11/12 | 1.77 | 11/23 | 38% / 33% | 27.2 / 29.6 |
| ±6 | 23/24 (p = 3.0e-6) | 12/12 | 3.59 | 17/23 | 67% / 54% | 24.6 / 27.4 |
| "left" / "right" edits | 16/24 (p = 0.15) | 9/12 | 0.25 | 10/23 | 25% / 25% | 29.0 / 29.7 |

- All broken videos come from DINO < 0.5. None comes from warp error.
- "Left" moved the camera left of the unsteered video in 5 of 24. "Right" moved it right in 16 of 24.
- At matched pan (steer.analyze H3, cam_dx), steering minus edit gives:
  - LPIPS +0.055 [−0.089, 0.186] against "right" (n = 8);
  - LPIPS +0.067 [0.035, 0.094] against "left" (n = 4).

  So steering is no closer to the unsteered video.

**What this shows:**
- On CogVideoX-2B the outcome-labelled pan vector carries over the direction and the timing (steps 10–30%) from Wan2.1.
- It does not carry over the clean range. Wan2.1 needed α 0.5–1 with 95% of videos intact. Here ±2 barely moves the pan, and turning the camera takes ±4–6, which breaks a third to two-thirds of videos and lowers CLIP, mostly for pushes to the left.
- Some of the DINO loss is expected, because a turned camera shows other parts of the scene. The CLIP drop is real damage.

**Paper.**
- Section 10 has a short "Camera pan" paragraph. The abstract, introduction, Section 10 opening, Limitations, Conclusion, compute counts and settings are updated.
- Appendix F gains a pan paragraph and two tables (`cogx_pan_screen.tex`, `cogx_pan_test.tex`).
- Ten small trims keep the main body within 8 pages, and the section title "Steering What the Model Does: Camera Pan" is shortened to "Steering Camera Pan".
- The video count is now 18,684 (Wan2.1 16,142, CogVideoX 2,542).

## 23 Dec 2026: CogVideoX-2B pan step-window screen: steps 10–30% order the pan in 6 of 6 scenes, but only at α ±4 (kernels `vms-cogx-pan-screen-a/-b`, account 3)

**Design.** `configs/cogx_pan_screening.yaml`, scenes 2–7, one seed, 162 videos:
- regression vector, blocks 15–19, add;
- four step windows at 25 steps: 0–10% = steps 0–1, 10–30% = 2–7, 30–60% = 8–14, 60–100% = 15–24;
- α ±1, ±2, ±4.

Unsteered cam_dx (+ = pans left) per scene: −3.04, +1.86, 0.00, −5.24, +1.91, +3.28.

**Results.** "Order" counts scenes where cam_dx at +α is above cam_dx at −α. "Shift" is the median of (cam_dx at +α) − (cam_dx at −α). DINO is over the 12 videos (6 scenes × ±α).

| Window | α | Order | Shift | Min DINO | Mean DINO | Broken |
|---|---|---|---|---|---|---|
| 0–10% | 1 / 2 / 4 | 5 / 3 / 4 of 6 | 0.02 / 0.02 / 0.10 | 0.67 at ±4 | 0.83 at ±4 | 0 |
| 10–30% | 1 / 2 / 4 | 6 / 5 / 6 of 6 | 0.08 / 0.51 / 2.42 | 0.57 at ±4 | 0.72 at ±4 | 0 |
| 30–60% | 1 / 2 / 4 | 6 / 6 / 6 of 6 | 0.05 / 0.11 / 1.30 | 0.43 at ±4 | 0.76 at ±4 | 1 at ±4 |
| 60–100% | 1 / 2 / 4 | 5 / 6 / 6 of 6 | 0.03 / 0.14 / 2.19 | 0.28 at ±4 | 0.69 at ±4 | 1 at ±2, 3 at ±4 |

- **Flips of direction at ±4.** Steps 10–30% flipped scenes 02 (−3.0 → +5.3), 05 (−5.2 → +0.7) and 06 (+1.9 → −1.6). Steps 60–100% flipped 03, 06 and 07 toward the right, but with more broken videos.
- **Prompt edits.** "… to the left" minus "… to the right" was positive in 4 of 6 scenes (+4.2, +1.5, +1.1, +2.4), about zero in one (+0.01) and negative in one (−0.14). Both edits mostly cut the pan toward zero, and each flipped two scenes.

**What this shows (6 scenes, 1 seed: screening):**
- On CogVideoX the pan responds at the same place as speed, steps 10–30%. It needs a far larger push: about ±4, against ±0.25–0.5 for speed. Steps 0–10% do not order it.
- The vector reads the direction best at steps 8–16, yet steering those steps (30–60%) does less. Where a direction is easiest to read is not where steering works.
- On the dose test's scene 01, ±2 on steps 10–30% had looked weak; ±4 is the working strength.

**Next.** The held-out test `configs/cogx_pan_reg_confirm.yaml`: scenes 8–19 × 2 seeds, steps 10–30%, α ±2/4/6, plus both prompt edits, 216 videos. It runs as kernels `vms-cogx-pan-confirm-a/-b` (account 3, `--source cogx-pan-vec`) and `-c/-d` (account 4, `--state vms-state-cogxpan`), `--split k/4`, started 23 Dec about 17:35 IST.

## 23 Dec 2026: CogVideoX-2B pan: recordings, vectors and dose test. Steps 10–30% barely move the camera; the direction is read at steps 8–16 (kernels `vms-cogx-pan-rec-a/-b`, `vms-cogx-pan-vec`, account 3)

**Recordings.** There were 30 scenes × 8 seeds of "<scene>, the camera pans quickly" (`configs/cogx_pan.yaml`), 240 runs. At the 0.2 margin, 100 pan left and 116 pan right, with 24 unlabelled. Mean |cam_dx| is 1.9.

**Vectors.**

| Vector | Held-out sign accuracy (mean / best) | Held-out correlation with cam_dx (mean / best) |
|---|---|---|
| Two-group (diff) | 0.83 / 1.00 | 0.52 / 0.84 |
| Regression with motion held fixed | 0.78 / 1.00 | 0.61 / 0.94 |

- For the regression vector, the held-out leak into motion is mean |r| 0.36.
- For both vectors the cleanest sites are steps 8–16 of 25, in blocks 13, 17 and 19. For speed on this model, step 0 was the cleanest.

**Dose test.** This is `configs/cogx_pan_dose.yaml`: scenes 0–1, one seed, blocks 15–19, add, with the regression vector.

| | Scene 00 (church) cam_dx | Scene 01 (lagoon) cam_dx |
|---|---|---|
| Unsteered | −0.47 | +2.31 |
| Steps 10–30%, α −2 … +2 | −0.56 … −0.45 | +1.43 … +2.78 (monotonic) |
| All steps, α −1 | −0.55 (DINO 0.45, broken) | −1.25 (flipped, DINO 0.88) |
| All steps, α +2 | −0.43 (motion 3.0, DINO 0.35) | +5.21 (DINO 0.63) |
| "… to the left" | +0.25 (DINO 0.34) | +1.58 |
| "… to the right" | −0.09 (DINO 0.39) | +1.35 |

**What this shows (2 scenes, 1 seed: pilot):**
- Steps 10–30% (steps 2–7) move the pan the right way but too little to flip it. Over all steps the vector flips the lagoon at α −1.
- The church barely pans to begin with, and steering does not change that.
- The direction words in the prompt went the intended way in only 1 of 2 scenes each, and on the church they changed the scene (DINO 0.34–0.39).

**Change of plan.** The plan had been no screening and a held-out test at steps 10–30%. Instead:
- A step-window screen on scenes 2–7 (`configs/cogx_pan_screening.yaml`: windows 0–10%, 10–30%, 30–60%, 60–100%, α ±1/2/4, 162 videos, kernels `vms-cogx-pan-screen-a/-b`, started 23 Dec about 13:45 IST).
- Then the held-out test on scenes 8–19 × 2 seeds (`configs/cogx_pan_reg_confirm.yaml`, 168 videos), with the window and strengths taken from the screen.

## 22 Dec 2026: CogVideoX-2B held-out confirmation: steps 10–30% beat the prompt edit at the same speed, and the cap cuts broken videos (kernels `vms-cogx-confirm-a…f`, accounts 2, 4 and 3)

- **Design:** `configs/cogx_confirm.yaml`. Held-out prompts 08–29 × seeds 0 and 1, blocks 15–19 on steps 10–30% (place A) and on all steps (place B), addition and cap, α {−0.5, −0.25, −0.125, +0.125, +0.25, +0.5, +1}, both prompt edits. 1,364 videos; all six kernels ended ok; no duplicate keys and no non-finite values. Unsteered motion runs from 0.12 to 10.55 (median 1.84), so ratios again.
- **Direction:** in both places and with both methods, the video at +α is faster than the one at −α in 44 of 44 scenes at ±0.125, ±0.25 and ±0.5 (sign test p ≈ 1e-13). Against the unsteered video, ±0.125 and ±0.25 move speed the intended way in 42–44 of 44.
- **Median motion ratio to the unsteered video, addition (cap), and broken videos:**

  | α | Steps 10–30% | Broken | All steps | Broken |
  |---|---|---|---|---|
  | −0.5 | 0.19 (0.21) | 9% (7%) | 0.05 (0.06) | 23% (20%) |
  | −0.25 | 0.43 (0.44) | 0% (0%) | 0.21 (0.23) | 11% (9%) |
  | −0.125 | 0.66 (0.66) | 0% (0%) | 0.46 (0.47) | 2% (2%) |
  | +0.125 | 1.28 (1.27) | 0% (0%) | 2.00 (1.88) | 7% (5%) |
  | +0.25 | 1.71 (1.70) | 5% (5%) | 3.59 (2.93) | 32% (25%) |
  | +0.5 | 2.87 (2.14) | 25% (20%) | 7.16 (5.21) | 84% (52%) |
  | +1 | 7.27 (3.92) | 68% (27%) | 13.9 (10.1) | 100% (80%) |

- **Prompt edits:** "very fast" moved speed the intended way in 37 of 44 (median ratio 2.51), "very slowly" in 40 of 44 (0.47). On Wan they managed 36 and 21 of 44. CogVideoX's T5 encoder reads these words; Wan's barely does when slowing down.
- **Steering against the prompt edit at the prompt's own speed** (steering minus edit, plain addition, mean and 95% bootstrap interval; negative ΔLPIPS and positive ΔDINO favour steering):

  | Edit | Place | n | ΔLPIPS | ΔDINO | Wan ΔLPIPS |
  |---|---|---|---|---|---|
  | "very fast" | steps 10–30% | 18 | −0.069 [−0.106, −0.032] | +0.082 [0.017, 0.164] | −0.106 |
  | "very fast" | all steps | 21 | −0.042 [−0.108, 0.023] | +0.078 [0.006, 0.158] | −0.188 |
  | "very slowly" | steps 10–30% | 19 | −0.111 [−0.189, −0.042] | +0.081 [0.043, 0.117] | −0.131 |
  | "very slowly" | all steps | 21 | −0.010 [−0.089, 0.067] | +0.070 [0.031, 0.104] | −0.130 |

  Warping error is 0.002–0.008 higher with steering (all steps against "very fast": +0.008 [0.002, 0.014]). The cap gives the same picture (steps 10–30%: −0.066 and −0.116).
- **Cap against addition at the same motion:** no difference worth the name. ΔLPIPS stays within ±0.014 and most intervals cross zero; at +2 on steps 10–30% the cap is slightly worse (+0.012 [0.004, 0.021]).
- **What this shows:**
  - **Steering on steps 10–30% changes the scene less than the prompt edit at the same speed, in both directions, on a second model family.** Toward "very fast" the gap is smaller than on Wan (−0.07 against −0.11).
  - **The window matters more on CogVideoX.** Steering all steps no longer beats the prompt edit on LPIPS (both intervals cross zero), though DINO still favours it. On Wan both places beat the edit.
  - **The cap does the same job as on Wan:** nothing at matched motion, fewer broken videos when over-dialled (steps 10–30% at +1: 68% to 27%; all steps at +0.5: 84% to 52%).
  - **The screening's flat spot does not hold.** With blocks 15–19 on held-out prompts the ratio keeps rising (1.71, 2.87, 7.27 at +0.25, +0.5, +1). The 17 Dec "saturation" came from the median over all six block groups (blocks 15–19 alone went 2.19 to 2.49 there). Do not claim it.
  - **The case for steering on this model** is the smaller scene change at a matched speed and a continuous dial, not that the prompt edit fails.
- **Not started:** pan on CogVideoX (account 3). Nothing ran on Kaggle between 18 and 22 Dec.

## 17 Dec 2026: CogVideoX-2B where and when: the early steps again, and depth barely matters (kernels `vms-cogx-screen-a/-b/-c/-a3`, `vms-cogx-calib`)

- **Design:** `configs/cogx_screening.yaml`, the Wan screening grid at half the strengths. 8 prompts (eval 00–07), seed 0, plain addition, 6 block groups × 5 step windows × α {−0.25, +0.25, +0.5}, plus the unsteered video and both prompt edits: 744 videos, about 206 s each on a T4, none non-finite.
- **Measure:** the motion ratio to the unsteered video of the same prompt, as a median over prompts. A mean difference would be one scene's: unsteered motion runs from 0.35 to 11.8 on these prompts (prompt 07 alone is 11.8).
- **By step window** (median over the 6 block groups and 8 prompts, 48 videos per cell):

  | Steps steered | Ratio at −0.25 | Ratio at +0.25 | Ratio at +0.5 | LPIPS at +0.25 | Broken at +0.5 |
  |---|---|---|---|---|---|
  | 0–10% | 0.66 | 1.51 | 1.92 | 0.24 | 12% |
  | **10–30%** | **0.37** | **2.19** | **2.04** | 0.30 | 6% |
  | 30–60% | 0.86 | 1.04 | 1.21 | 0.15 | 0% |
  | 60–100% | 0.95 | 1.03 | 1.06 | 0.11 | 0% |
  | all steps | 0.16 | 2.86 | 3.24 | 0.52 | 100% |

- **By block group, on steps 10–30%:**

  | Blocks | Ratio at −0.25 | Ratio at +0.25 | Ratio at +0.5 |
  |---|---|---|---|
  | 0–4 | 0.36 | 2.42 | 2.00 |
  | 5–9 | 0.39 | 2.29 | 2.48 |
  | 10–14 | 0.46 | 2.15 | 2.48 |
  | 15–19 | 0.45 | 2.19 | 2.49 |
  | 20–24 | 0.45 | 2.14 | 2.48 |
  | 25–29 | 0.37 | 2.18 | 2.28 |

- **Direction, scene by scene:** the video at +0.25 is faster than the one at −0.25 in 238 of 240 scene pairs (30 places × 8 scenes), and in 48 of 48 on steps 10–30%.
- **Prompt edits on these 8 prompts:** "very fast" and "very slowly" both moved speed the intended way in 8 of 8 (median ratio 2.7 and 0.55). On Wan they were unreliable; the 44-video confirmation will show whether this holds.
- **What this shows:**
  - **When:** the same answer as on Wan. Steps 10–30% carry the effect, and steps 30–100% change motion by 3–21%. Steering all steps moves more, but with far more scene change (LPIPS 0.52 against 0.30) and every video broken at +0.5.
  - **Where:** unlike Wan, the block group barely matters. All six give a ratio of 2.1–2.4 at +0.25. On Wan blocks 15–24 were strongest and the first and last groups weakest.
  - **Saturation:** on steps 10–30% the speed-up stops growing between +0.25 and +0.5 (2.19 and 2.04), while scene change keeps rising (LPIPS 0.30 to 0.45).
  - **Slowing down works here.** −0.25 on steps 10–30% cuts motion to 0.37 of the unsteered video. On Wan there was no room to slow.
- **Calibration** (`cogx-calib`, 40 unsteered runs, 184 s each): `ranges_speed_cogx2b_f25.pt`, 25 steps × 30 blocks. In blocks 15–19 the natural range is about 3.8–4.2 times the vector's length wide.
- **Same setting, same video.** A continuation kernel pushed by mistake (`cogx-screen-a2`) could see only split A's results and remade 138 videos that account 2 had already made. Every metric of those 138 matches the original exactly, across two accounts and sessions. The cost was about 4 kernel-hours on account 1; `cogx-screen-a3`, given all results as state, made the missing 75.
- **Decision:** the steering-vs-prompt test uses the same place as Wan, blocks 15–19 on steps 10–30% (place A) and on all steps (place B). It was fixed from the six prompts complete at the time; the two added prompts do not change it. `configs/cogx_confirm.yaml`: held-out prompts 08–29 × 2 seeds, addition and cap, α {−0.5, −0.25, −0.125, +0.125, +0.25, +0.5, +1}, both prompt edits: 1,364 videos.
- **Started 13:10–13:20 IST:** six kernels `cogx-confirm-a…f` on accounts 2, 4 and 3 (two each), `--state vms-state-cogx --split k/6 --hours 9`.

## 16 Dec 2026: CogVideoX-2B speed vector and dose test: it steers, at about half Wan's strengths (kernels `vms-cogx-collect-a/-b`, `vms-cogx-vec`, account 1)

- **Recording:** 240 runs (60 speed pairs × 2 seeds × fast and slow), 25 frames × 25 steps, 176–192 s per run, all finite. Two kernels of about 3 h each.
- **Vector** (`vectors_speed_cogx2b_f25.pt`, 25 steps × 30 blocks × 1,920 dims; 48 training and 12 held-out pairs):
  - Held-out pair accuracy: mean 0.86 over all sites, lowest 0.67. With 12 pairs one pair is 0.08.
  - At step 0 it is 1.00 in 12 of the first 14 blocks and 0.83–0.92 in blocks 14–29.
  - Consistency is highest at step 0 in blocks 0–9 (0.71–0.83; best site step 0, block 1) and about 0.4 in blocks 15–29. So the direction is easiest to read early and shallow, as on Wan.
- **Dose test** (`configs/cogx_dose.yaml`, 26 videos, 2 prompts, seed 0, blocks 15–19, plain addition). Motion per video, fox / wolf prompt:

  | Condition | Motion | DINO to unsteered | Note |
  |---|---|---|---|
  | unsteered | 2.50 / 3.37 | | |
  | steps 10–30%, α −1 | 0.13 / 0.13 | 0.40 / 0.51 | nearly frozen |
  | steps 10–30%, α −0.5 | 0.45 / 0.37 | 0.70 / 0.46 | wider shot, animal almost still |
  | steps 10–30%, α +0.5 | 2.59 / 5.76 | 0.82 / 0.73 | clean |
  | steps 10–30%, α +1 | 6.06 / 4.66 | 0.66 / 0.56 | motion blur, blue tint |
  | steps 10–30%, α +2 | 4.34 / 17.8 | 0.12 / 0.02 | destroyed |
  | all steps, α −0.5 | 0.09 / 0.04 | 0.20 / 0.55 | frozen |
  | all steps, α +0.5 | 2.75 / 5.99 | 0.60 / 0.56 | blur, warp error 4–5× the unsteered video's |
  | all steps, α +1 and +2 | 26–38 | 0.02–0.04 | destroyed |
  | "very fast" edit | 2.57 / 7.60 | 0.84 / 0.74 | |
  | "very slowly" edit | 0.95 / 1.83 | 0.78 / 0.79 | |

- **Looked at the videos** (frame strips of both prompts): the unsteered and prompt-edit clips are coherent. −0.5 gives a wider, calmer shot; +0.5 on steps 10–30% keeps the scene; +1 there and +0.5 on all steps smear.
- **What this shows:**
  - The speed vector steers a second model family in both directions, and the early steps are enough, as on Wan.
  - CogVideoX-2B is about twice as sensitive per α: its clean range ends near +0.5 on steps 10–30% (Wan: about +1).
  - Its unsteered clips move a lot (2.5–3.4, against Wan's 0.4 median), so slowing down has room here. On Wan it did not.
- **Caveats:**
  - Two prompts and one seed: a scale check, not a result.
  - Both unsteered clips are tracking shots: cam_dx is 2.56 / 3.58 and motion without the camera only 0.14 / 0.32. So "motion" here is mostly the camera following the animal. Report motion_obj next to motion for this model.
  - At α +0.5 the fox prompt barely changed (2.50 → 2.59) while the wolf prompt rose by 2.4.
- **Decision:** the screening uses α −0.25, +0.25 and +0.5 (half of Wan's), on the same 6 block groups × 5 step windows, 8 prompts, seed 0, with the prompt edits: 744 videos (`configs/cogx_screening.yaml`).
- **Started 12:40–12:46 IST:** `cogx-screen-a` (account 1, split 0/3), `cogx-screen-b` (account 2, 1/3), `cogx-screen-c` (account 4, 2/3), about 7 h each, and `cogx-calib` (account 1, the ranges for the cap, about 2 h). Accounts 2 and 4 read the vector from their own dataset `vms-state-cogx`.

## 15 Dec 2026: a second model family, CogVideoX-2B: port and T4 benchmark (kernel `vms-cogx-start`, account 1)

- **Why:** the paper's first limitation is "one model family". CogVideoX-2B differs from Wan where it matters here:
  - text and video tokens share one attention (Wan reads the text by cross-attention);
  - a T5 text encoder;
  - DDIM sampling;
  - both guidance passes in one batch.
- **Port:**
  - `model.family: cogvideox` selects it (`configs/cogx*.yaml`).
  - The hooks handle the batched passes: row 0 is the negative prompt, row 1 the prompt.
  - `steer.text_cache` encodes with its T5 on the GPU in fp16, 226 padded tokens per prompt, as its pipeline does: 421 prompts at 0.3 s each.
  - 38 tests pass, on the laptop and on Kaggle.
- **Benchmark (T4, fp16, 480 × 720, guidance 6, VAE tiling):**

  | Setting | Without decode | With decode | Peak memory |
  |---|---|---|---|
  | 25 frames, 25 steps | 180 s | 200 s | 7.6 GB |
  | 49 frames, 25 steps | 485 s | 523 s | 7.7 GB |
  | 49 frames, 50 steps (its default) | 971 s | 1,009 s | 7.7 GB |

- **Samples** (`results/kaggle/cogx-start/vms_out/bench/sample_frames_*.png`, the fox prompt): all three are coherent. 25 steps look slightly brighter and softer than 50.
- **Hook check:** 4 recordings (`collect --limit 1`, 25 frames) ran with the expected 25 steps each, 164–181 s per run.
- **Decision:** the CogVideoX experiments use 25 frames and 25 steps (`configs/cogx_f25.yaml`, 3 s of video at 8 fps). 49 frames would cost about 2.6× more.
- **Next:** record the 60 speed pairs × 2 seeds (`cogx-collect-a/-b`), build the vector and run a dose test (`cogx-vec`), then the block × step screening and the steering-vs-prompt test.

## 14 Dec 2026: 81 frames (Wan's native 5 s): the 17-frame vectors still steer speed and pan (K3 main, Kaggle T4, 138 videos)

- **Where:** `long81` on Kaggle, kernels `long81-a/-b` (account 3) and `long81-c` (account 4), about 25 min per video with scoring. `long81-a` hit the 10 h budget with 5 pan videos left (scenes 08 and 09); `long81-d` finished them on 15 Dec.
- **Design:**
  - The 17-frame vectors (`vectors_speed.pt`, `vectors_pan_reg.pt`), with `vectors_any_length`.
  - Blocks 15–19 on steps 10–30%, seed 0.
  - Speed: held-out prompts 08–17. Pan: eval scenes 00–09.
  - The smoke videos (all steps, α 2) are in the same folders.

**Speed (`long81_speed`, 60 of 60 videos plus the smoke run's 8).**
- **Unsteered motion:** median 0.38.
- **Prompt edits:**
  - "very fast" sped up 8 of 10 videos (median +0.30, LPIPS 0.32);
  - "very slowly" slowed 5 of 10, which is chance (median 0.00).
- **Steering, steps 10–30%:**

  | α | faster | median Δmotion | LPIPS | DINO | broken |
  |---|---|---|---|---|---|
  | +0.25 | 9/10 | +0.19 | 0.12 | 0.94 | 0% |
  | +0.5 | 9/10 | +0.38 | 0.17 | 0.87 | 0% |
  | +1 | 10/10 | +1.81 | 0.26 | 0.81 | 10% |
  | +2 (smoke, 2 prompts) | 2/2 | +24.6 | 0.43 | 0.77 | 2/2 |

- **At "very fast"'s own speed (H3), steps 10–30%:** ΔLPIPS −0.181 [−0.330, −0.081], ΔDINO +0.278 [+0.156, +0.400], Δwarp_err −0.001, ΔCLIP −0.73 [−3.37, +0.82]. Only 5 prompts reached a matchable speed, so this is supportive but small. "Very slowly" gave nothing to match.

**Pan (`long81_pan`, 70 of 70 videos):** with the regression vector, +α pans further than −α.
- At α 0.5: in 10 of 10 scenes (p = 0.002), median difference +0.15, all intact, DINO 0.86.
- At α 1: in 10 of 10, median +0.43, 90% / 100% intact, DINO 0.72–0.75.
- The prompt edits "pans quickly to the left / right" moved the camera the intended way in 7 of 10 and 5 of 10 videos.

**What this shows:**
- **The knobs work at Wan's native length without new recordings.** Vectors recorded on 17-frame clips (1 s) steer 81-frame clips (5 s).
- **The same steps window and blocks work.**
- **The α scale shifts:** at 17 frames α +1 on steps 10–30% added +2.7 (confirmation); here it adds +1.8. All steps is far too strong at 81 frames (smoke: α 0.5 gave +7.9 to +16.8).
- **The paper can report every main result at 81 frames:** speed knob vs prompt edits, pan direction. The cap and the 14B were not run at 81 frames.

## 10 Dec 2026: the paper runs K1–K3 on Kaggle T4: free-form prompts, both guidance passes, 81 frames (1,322 videos)

- **Why:** reviewer questions from the paper plan (`paper/PLAN.md`): prompts all from our template (K1), the prompt pass only (K2), short clips (K3). The A100 is gone, so everything ran on Kaggle T4 x2 (accounts 1–4), Wan2.1-1.3B.
- **Stages:** `encode-free` (CPU), `free` (4 kernels), `both-passes`, `long-smoke`, all with `--state vms-state`. The merged tables are in `results/combined/vms_out/sweep/{speed_free,pan_free,confirm_both,long81_speed,long81_pan}`, and the summaries in `figures/<name>/summary.md`.
- **Prompts (K1):** from VBench, not written by us (`prompts/build_free_prompts.py`).
  - **Speed:** 20 prompts drawn at random from VBench's motion list, after dropping prompts that already state a speed or describe a still subject. The edits insert only "very fast" / "very slowly".
  - **Pan:** VBench's 10 pan scenes plus 10 drawn at random from its general list. The neutral prompt has no camera words; the edits are VBench's own ", pan left" / ", pan right".

**K1, speed on VBench prompts (`speed_free`, 680 videos, 20 prompts × 2 seeds): H3 replicates.**
- **Prompt edits:**
  - "very fast" sped up 34 of 40 videos (median +1.41, LPIPS 0.46);
  - "very slowly" slowed 23 of 40, which is chance (median −0.05). Unsteered motion median is 0.58.
- **Steering, steps 10–30%:** moves speed the intended way in 40 of 40 videos at every α from −1 to +2. The median change is −0.45 at −1 and +2.13 at +1, with DINO 0.71–0.88 for |α| ≤ 1.
- **At the prompt's own speed (H3),** steering minus prompt edit:

  | edit | place | n | ΔLPIPS | ΔDINO | Δwarp_err | ΔCLIP |
  |---|---|---|---|---|---|---|
  | "very fast" | all steps | 18 | −0.150 [−0.208, −0.090] | +0.158 [+0.078, +0.231] | +0.018 [+0.010, +0.029] | −0.34 [−0.86, +0.16] |
  | "very fast" | steps 10–30% | 17 | −0.113 [−0.152, −0.074] | +0.142 [+0.085, +0.203] | +0.009 [+0.005, +0.014] | −0.74 [−1.48, −0.03] |
  | "very slowly" | all steps | 17 | −0.177 [−0.227, −0.131] | +0.188 [+0.129, +0.249] | −0.002 [−0.007, +0.002] | −0.71 [−1.30, −0.19] |
  | "very slowly" | steps 10–30% | 17 | −0.186 [−0.235, −0.144] | +0.186 [+0.124, +0.243] | −0.001 [−0.006, +0.002] | −0.66 [−1.31, −0.03] |

- **Reading:**
  - Scene preservation matches the template prompts (17 frames: ΔLPIPS −0.11 to −0.19).
  - Costs, as before: speeding up adds a few more glitches (warp_err +0.009 to +0.018).
  - New: a small CLIP drop (−0.3 to −0.7). Report it.

**K1, pan on VBench scenes without camera words (`pan_free`, 360 videos, 20 scenes × 2 seeds, regression vector, blocks 15–19, steps 10–30%): direction steers; VBench's wording does not.**

| α | pairs + > − | scenes | median difference (% width / frame) | intact (+ / −) | DINO |
|---|---|---|---|---|---|
| 0.5 | 34/40 (p = 8e-6) | 17/20 | +0.23 | 100% / 100% | 0.86 |
| 1 | 39/40 (p = 7e-11) | 19/20 | +0.56 | 98% / 98% | 0.78–0.80 |
| 1.5 | 40/40 (p = 2e-12) | 20/20 | +0.57 | 75% / 85% | 0.64–0.71 |

- **Unsteered:** median cam_dx −0.02; only 10 of 40 videos pan clearly.
- **VBench's prompt edits fail:** ", pan left" raised cam_dx in 26 of 40 videos, and ", pan right" raised it in 25 of 40. Both moved it the same way, so the direction is not followed.
- **Reading:** the pan vector, learned on "<scene>, the camera pans quickly" prompts, gives a directed pan to free-form prompts that never mention the camera. This is stronger than the 5 Nov confirmation, where the prompt asked for a pan.

**K2, steering both guidance passes (`confirm_both`, 242 videos, prompts 08–29, seed 0): steering the negative-prompt pass too cancels most of the effect.** Paired with the prompt-pass-only videos of `confirm`, with the same prompt, seed, place and α:

| steps | α | Δmotion, prompt pass only | Δmotion, both passes | LPIPS, prompt only / both | broken, prompt only / both |
|---|---|---|---|---|---|
| 10–30% | −0.5 | −0.22 | −0.06 | 0.34 / 0.14 | 0% / 0% |
| 10–30% | +0.5 | +0.73 | +0.09 | 0.29 / 0.12 | 0% / 0% |
| 10–30% | +1 | +2.68 | +0.17 | 0.41 / 0.19 | 9% / 0% |
| 10–30% | +2 | +9.99 | +0.45 | 0.50 / 0.26 | 50% / 5% |
| all | +0.5 | +8.12 | +0.22 | 0.43 / 0.20 | 41% / 0% |
| all | +1 | +18.8 | +0.69 | 0.58 / 0.29 | 96% / 0% |
| all | +2 | +35.3 | +4.71 | 0.78 / 0.41 | 100% / 27% |

- **The effect shrinks:** at the same α, steering both passes changes motion 4–40× less. In 19–22 of 22 videos per condition it moves less than steering the prompt pass alone.
- **Why:** the guided prediction is uncond + 5·(cond − uncond). An edit to the prompt pass only is multiplied by the guidance scale; the same edit on both passes mostly cancels in the difference.
- **Reading:** steer the prompt pass, as we did. Steering both passes is not a better method, just a much weaker push. A matched-motion comparison would need about 10× larger α (not run).

**K3, 81 frames (`long-smoke`): T4 benchmark and the 17-frame vectors at 81 frames.**
- **Benchmark (T4, fp16, VAE tiling):**
  - 49 frames: 422 s per video without decode, 568 s with.
  - 81 frames: 1,046 s and 1,289 s; about 25 min per video with scoring.
  - Peak memory as reported by `steer.bench`: 4.7–4.9 GB.
- **Speed, 2 prompts × seed 0,** with the 17-frame vector (`vectors_any_length`):

  | prompt (unsteered motion) | steps 10–30%, α 0.5 / 1 / 2 | DINO | all steps α 0.5 (DINO) | "very fast" / "very slowly" |
  |---|---|---|---|---|
  | 08 (0.18) | 0.56 / 12.0 / 31.9 | 0.92 / 0.86 / 0.85 | 16.8 (0.88) | 0.15 / 0.23 |
  | 09 (0.26) | 1.22 / 3.72 / 17.7 | 0.85 / 0.81 / 0.69 | 7.9 (0.66) | 0.41 / 0.40 |

  - **The 17-frame vector steers 81-frame clips,** with no new recordings.
  - **Neither prompt edit changed the speed** at 81 frames.
  - **All steps is far too strong at this length.**
- **Pan, 2 scenes:** α +1 panned further than −1 in 2 of 2 scenes (median difference +0.47); one of the two +1 videos broke.
- **Next:** `long81` (60 speed and 70 pan videos, steps 10–30% only, `long81-a/-b` on account 3 and `long81-c` on account 4).

## 6 Nov 2026: Wan2.1-14B: speed and pan steering carry over, cleaner but about 3× weaker per α (A100, 1,824 videos)

- **Where:**
  - `jobs.sh w14b-speed` on vms-a100 and `w14b-pan` on vms-a100b, one 14B process per GPU (bf16), about 66 s per video.
  - On 5 Nov vms-a100 was released at 437 of 984 speed videos. The rest ran on vms-a100b after pan (`w14b-speed-rest`, `/work/after_pan.sh`).
- **Configs:** `w14b_screening.yaml` (the 1.3B screening grid over the 14B's 40 blocks, 8 prompts × seed 0) and `w14b_pan.yaml` (outcome regression vector, the 1.3B pan confirmation design).
- **Files:**
  - Videos: `results/a100/sweep/w14b_*`.
  - Summaries: `results/combined/vms_out/figures/w14b_*/summary.md`.
  - Vectors: `vectors_speed_w14b.pt`, `vectors_pan_reg_w14b.pt`, `vectors_pan_w14b.pt`; cap ranges: `ranges_speed_w14b.pt`.

**Recordings and vectors:**
- **Speed:** the held-out pair accuracy is 1.00 already at steps 0–1 in blocks 2–23, as on the 1.3B.
- **Pan, 240 recordings:**
  - The 14B pans less on its own: 144 barely move sideways (|cam_dx| < 0.05), 25 pan clearly left and 9 clearly right. The 1.3B gave 58 / 4.
  - Regression vector: held-out correlation 0.49, leak into motion 0.09. Diff vector: 0.50 and 0.21.

**Pan direction, per scene.** Same test as the 5 Nov entry: pairs out of 40, scenes out of 20, regression vector, steps 10–30%. Block groups 5–9, 20–24, 35–39 of 40, at about the same relative depths as the 1.3B's 5–9, 15–19, 25–29 of 30.

| model | α | pairs + > − (by block group) | scenes | median difference | intact | DINO |
|---|---|---|---|---|---|---|
| 14B | 0.5 | 35, 37, 34 (p ≤ 8e-6) | 17–19 | +0.05 to +0.06 | 98–100% | 0.84–0.85 |
| 14B | 1 | 37, 37, 36 (p ≤ 2e-7) | 19 | +0.13 to +0.18 | 93–98% | 0.75–0.78 |
| 14B | 1.5 | 38, 38, 39 | 19 | +0.21 to +0.30 | 88–98% | 0.67–0.72 |
| 1.3B | 0.5 | 38, 39, 39 | 20 | +0.42 to +0.46 | 95–98% | 0.78–0.81 |
| 1.3B | 1 | 40, 38, 40 | 20 | +0.66 to +0.81 | 78–88% | 0.66–0.73 |
| 1.3B | 1.5 | 38, 40, 40 | 20 | +0.80 to +0.91 | 45–75% | 0.47–0.61 |

**Side effect on total motion (14B):**
- At every α and block group, the median change in motion is −0.02 to +0.06, and 14–25 of 40 videos get busier, which is chance.
- One exception: blocks 35–39 at +1.5 (−0.11).
- On the 1.3B the same vector made 23–29 of 40 busier (+0.04 to +0.20 at +α).
- cam_dx moves both ways about equally: −0.04 to −0.08 at −1, +0.07 to +0.08 at +1.

**Speed screening (14B).**
- Median change in motion from the unsteered video, range over the 8 block groups. 8 prompts, seed 0.
- The 14B's unsteered videos are calmer: median motion 0.17, vs 0.40 for the 1.3B.

| steps | α −0.5 | α +0.5 | α +1 | 1.3B α +0.5 |
|---|---|---|---|---|
| 0–10% | −0.07 | +0.13 to +0.27 | +0.39 to +0.91 | +0.13 to +0.20 |
| 10–30% | −0.07 to −0.08 | +0.18 to +0.30 | +0.46 to +0.81 | +0.57 to +0.70 |
| 30–60% | −0.04 to −0.06 | +0.08 to +0.10 | +0.16 to +0.42 | +0.09 to +0.16 |
| 60–100% | −0.03 to −0.04 | +0.05 to +0.08 | +0.22 to +0.62 | +0.10 to +0.30 |
| all | −0.11 to −0.13 | +1.39 to +3.35 | +1.84 to +6.26 | +1.87 to +4.75 |

- **Intact:** DINO > 0.5 in 100% of steered videos, except all steps at α 1 (75–88%).
- **Prompt words:** "fast" raised motion by +1.92 on average (LPIPS 0.44), and "slow" lowered it by 0.18. Both are means over 8 videos.

**What this shows:**
- **Both knobs carry over to a 10× larger model.**
  - Pan direction holds in 17–19 of 20 held-out scenes and in every block group.
  - The speed vector works at every depth, with the early steps doing most of the work, as on the 1.3B.
- **The 14B is sturdier.**
  - At α 1.5, 88–98% of pan videos stay intact (1.3B: 45–75%).
  - The regression vector changes the pan without changing total motion at all.
- **It needs more push.**
  - At the same α (in units of |v|), pan moves about 3–4× less than on the 1.3B, and speed at 10–30% about 2–3× less.
  - At equal DINO (about 0.70: 14B α 1.5, 1.3B α 1) the 14B still pans about 3× less. So it is less steerable per unit of change in look, not just differently scaled.
  - The next 14B pan run should try α 2–4.
- **Prompt edits still don't set the pan direction:**
  - "… pans quickly to the left" raised cam_dx in 21 of 40 videos;
  - "… to the right" lowered it in 22 of 40.
  - Both are chance, as on the 1.3B.
- **Caveat:** the speed screening is 8 prompts × 1 seed, a pilot. The 14B speed confirmation (steering vs rewording vs cap) is still to run.

## 5 Nov 2026: pan direction confirmed; the regression vector steers it without adding motion (A100, 2,520 videos)

- **Where:** both A100 pods, `SHARDS='0/4 1/4' jobs.sh pan-confirm` on one and `'2/4 3/4'` on the other. About 29 s per video, 5.2 h.
- **Configs:** `pan_confirm.yaml` (outcome diff vector), `pan_reg_confirm.yaml` (outcome regress vector), `pan_promptvec_confirm.yaml` (prompt-contrast vector, "pans left" − "pans right").
- **Design:** the same for all three vectors.
  - 20 held-out eval scenes × 2 seeds.
  - Steps 10–30%, blocks 5–9, 15–19 and 25–29.
  - α ±0.5, ±1, ±1.5. The prompt vector used ±3, ±6, ±9: its norm is about 6× smaller, so α 6 matches the others' α 1 in size.
- **Files:**
  - Summaries: `results/combined/vms_out/figures/<name>/summary.md`.
  - Videos: `results/a100/sweep/<name>/videos`.

**Per-scene direction test.** "Pairs" means the cam_dx at +α is larger than at −α for the same scene and seed. Each count is out of 40, with p from a two-sided sign test. "Scenes" averages each scene's two seeds first, so it is out of 20. Intact means DINO > 0.5 and warp under 4× the unsteered video's, given at +α / −α.

| vector | α | pairs + > − (by block group: 5–9, 15–19, 25–29) | scenes | median difference (% width / frame) | intact |
|---|---|---|---|---|---|
| outcome, diff | 0.5 | 36, 34, 36 | 18–20 | +0.08 to +0.16 | 93–100% |
| outcome, diff | 1 | 38, 37, 38 (p ≤ 2e-8) | 18–20 | +0.36 to +0.52 | 85–90% |
| outcome, diff | 1.5 | 38, 38, 39 | 20 | +0.62 to +0.75 | 68–80% |
| outcome, regress | 0.5 | 38, 39, 39 (p ≤ 1.5e-9) | 20 | +0.42 to +0.46 | 95–98% |
| outcome, regress | 1 | 40, 38, 40 | 20 | +0.66 to +0.81 | 78–88% |
| outcome, regress | 1.5 | 38, 40, 40 | 20 | +0.80 to +0.91 | 45–75% |
| prompt contrast | 3 / 6 / 9 | 13–22 (p ≥ 0.04, no consistent sign) | 5–12 | −0.15 to +0.03 | 60–100% |

**Side effect on total motion.** Median change from the unsteered video, over 120 videos per α (all three block groups):

| vector | α | motion | videos with more motion | cam_dx |
|---|---|---|---|---|
| outcome, diff | −1 / +1 | +0.48 / −0.15 | 119 / 18 of 120 | −0.22 / +0.10 |
| outcome, regress | −1 / +1 | +0.02 / +0.17 | 71 / 83 of 120 | −0.24 / +0.38 |
| prompt contrast | −6 / +6 | +1.39 / −0.39 | 120 / 2 of 120 | −0.01 / −0.05 |

**What this shows:**
- **Pan direction is steerable, confirmed.** Both outcome vectors work on held-out scenes in every block group. The screening's 8/8 holds at 20 scenes × 2 seeds.
- **The regression vector is the better one:**
  - **At about the same damage:** at α 0.5 it moves the pan 3–5× more than the diff vector does (+0.44 vs +0.08 to +0.16 median), with 95% of videos intact.
  - **It changes direction without adding motion:** motion barely moves (+0.02 at −α, +0.17 at +α), and cam_dx moves both ways.
  - **The diff vector is partly a motion vector:**
    - −α makes almost every video busier (119 of 120) and pushes the pan one way;
    - +α calms the video and barely pans (+0.10).
    - This matches its held-out leak into motion (0.46, vs 0.18 for regress). Holding motion fixed in the regression is what separates the two.
- **The prompt-contrast vector carries motion, not direction.**
  - At matched size it changes total motion strongly (+1.39 at −6, every video) and the pan not at all.
  - So the difference between "pans left" and "pans right" in the activations is about how much moves, not which way.
- **Prompt edits still fail:** "… pans quickly to the left" moved the camera left in 17 of 40 videos, and "… to the right" moved it right in 18 of 40.
- **Recommended setting:** regression vector, steps 10–30%, any of the three block groups, α 0.5–1.
- **Effect size:** at α 1 the median difference between +α and −α is about 0.7% of the frame width per frame, about 11% of the frame over a 17-frame clip.

## 4 Nov 2026 (evening): motion and dolly confirmations, outcome-labelled pan and zoom (A100, 3,048 videos)

- **Where:** both A100 pods. `jobs.sh motion-confirm dolly2` on one, `jobs.sh pan zoom` then `pan-reg zoom-reg` on the other. About 29 s per video.
- **Files:** the tables and summaries are in `results/combined/vms_out/figures/<name>/summary.md`. The videos are in `results/a100/sweep/<name>/videos`.
- **Intervals:** over prompts. The pan and zoom runs are screenings: 8 scenes, 1 seed.

**Amount of motion: confirmed (`motion_confirm`, 744 videos, 12 prompts × 2 seeds, b15–19).**
- **Steering vs the prompt edit (H3):** at the motion the "more motion" prompt edit reached, steering keeps the scene much closer:
  - ΔLPIPS −0.24 to −0.26;
  - ΔDINO +0.32 to +0.41;
  - all intervals exclude 0, on steps 10–30% and on steps 60–100%.
- **Late steps work:** steps 60–100% steer as strongly as 10–30%. This differs from speed, which is set early.
- **Cap vs add:**
  - **At matched motion:** no difference in LPIPS or DINO. Warping error is slightly lower with the cap on late steps (−0.003 to −0.010).
  - **At the same strength:** the cap limits the damage. On steps 60–100% at α ≥ 1, it breaks 50% of videos, against 96–100% for add.
- **"Less motion" is still untestable:** the unsteered videos are nearly still. The "less motion" prompt edit lowered motion in only 12 of 24 videos.

**Camera moves forward, without style words (`dolly2`, 744 videos): weak and unreliable.**
- **The vector:** "the camera moves forward through the scene" vs "the camera stays still".
- **Steering, steps 0–30%, α 0.75–1:**
  - forward flow rises in only 12–13 of 24 videos;
  - median +0.05;
  - the mean (+0.37) comes from a few videos.
- **Steering, all steps:** it moves forward only once the video is broken (α ≥ 1: DINO 0.24, 1 of 24 intact).
- **The prompt edit is more reliable:** forward in 17 of 24 videos, median +0.12, DINO 0.69.
- **H3:** steering kept the scene better than the prompt (ΔLPIPS −0.14, ΔDINO +0.20). But only 5 prompts reached the prompt's level, so this is not a result.
- **Reading:** forward camera motion is not steerable in a usable way at this size and length.

**Pan direction: the outcome-labelled vector steers it; the prompt-contrast vector does not (`pan`, `pan_reg`, `pan_promptvec`, 936 videos).**
- **Recording:** 30 scenes × 8 seeds of "<scene>, the camera pans quickly" (`steer.outcome record`).
  - The model nearly always pans one way: cam_dx median +0.09; 58 runs ≥ +0.2 and 4 ≤ −0.2.
  - So the labelled groups are lopsided.
- **Two outcome vectors from the same runs:**
  - **diff:** labelled groups, margin 0.2.
  - **regress (new):** within-scene least squares over all 240 runs, with total motion held fixed.
  - **Held-out quality:** correlation with cam_dx 0.51 vs 0.59; leak into total motion 0.46 vs 0.18.
  - **Similarity:** the two vectors have cosine 0.85. Cosine with the prompt-contrast vector ("pans left" − "pans right") is only 0.24 and 0.07.
- **Per-scene test:** does +α give a larger cam_dx than −α in the same scene?

| vector | steps 10–30%, α ±1: scenes where + > − (all three block groups) | median difference (% width / frame) | intact (DINO > 0.5) |
|---|---|---|---|
| outcome, diff | 8/8, 8/8, 8/8 | +0.25 to +0.35 | 7 of 8 each |
| outcome, regress | 8/8, 6/8, 8/8 | +0.41 to +0.62 | 6–7 of 8 |
| prompt contrast | 1/8, 1/8, 1/8 (the other way) | −0.05 to −0.06 | 8 of 8 |
| prompt edit "… to the left / right" | 5 of 8 and 4 of 8 videos moved the intended way | | |

- **What the table means:**
  - 8 of 8 is p = 0.008 by sign test, two-sided.
  - The effect is +0.25 to +0.6 % of the width per frame, about 4–10% of the frame over the clip.
- **Other steps:**
  - Steps 0–10%: the outcome vectors act less consistently (4–7 of 8).
  - All steps: too strong. Most videos break; at α ±2, DINO is about 0.
- **Prompt vector strength:** its norm is about 6× smaller (0.30 vs 1.6–2.1), so at the same α it pushes far less. Its consistent wrong-way push is small.
- **Reading:**
  - The pan direction is linearly present in the block outputs, and adding it steers the camera.
  - It is a different direction from the one the "left/right" words produce. Those words are read but not turned into motion.
  - This is the case outcome labelling was built for.
- **Needs confirming:** more scenes and seeds, steps 10–30%, finer α, and the prompt vector at a matched norm.

**Zoom: nothing steers it (`zoom`, `zoom_reg`, 624 videos).**
- **Recording:** 110 runs zoom in (≥ +0.05) and 18 zoom out.
- **The diff vector does not predict zoom:** held-out correlation −0.26.
- **Per scene:** no place gives + > − in more than 6 of 8 scenes, with either vector. The prompt edits "zooms in / out" worked in 2 and 3 of 8.
- **Reading:** at 17 frames the model barely zooms, so there is little to learn from. Try again at 81 frames.

**Changes to the code:**
- `steer.outcome` has `outcome.method: regress` with `controls`.
- The held-out scores now include a correlation with the measure and a "leak" into each control.
- `vector_name` lets a second vector from the same recordings have its own file.
- New configs: `pan_reg.yaml`, `zoom_reg.yaml`.
- 36 tests pass.

## 4 Nov 2026: the rest of the Wan2.1-1.3B plan (seed 1, E4, E6 motion and dolly, E7 33 frames and VBench)

- **Where the runs happened:**
  - Kaggle ran motion part 1 (account 3) and the 33-frame test (account 4).
  - Welldoc's A100 ran everything else; see "A100 on AKS" in 04_HOW_TO_RUN. It took about 19 s per video including scoring, against about 2.3 min on a T4.
- **Where the merged results are:** `results/combined/vms_out`. The summaries are in `figures/<name>/summary.md` and `figures/confirm/vbench_summary.md`.
- **Intervals:** over prompts, as before.

**Speed screening replicates across seeds (seed 1, 728 videos).**
- **Agreement:** per-condition change in motion, seed 0 vs seed 1, has Pearson r = 0.97 and rank r = 0.98 (n = 90 conditions). The top-10 places are the same in both seeds.
- **Same pattern in both seeds:** the largest effects come from all steps and steps 10–30%, and blocks 15–24 are strongest.

**E4, one vector shared by all steps: at least as good as per-step vectors (616 videos, complete).**
- **At matched motion, all steps:** shared minus per-step gives:
  - ΔLPIPS −0.042 / −0.068 / −0.050 at +1 / +2 / +4, with intervals excluding 0;
  - ΔDINO +0.03 to +0.05;
  - Δwarp_err −0.003 to −0.010.
- **Steps 10–30%:** no difference.
- **Against the prompt edit:** at "very fast"'s speed, shared ΔLPIPS is −0.234 [−0.281, −0.185] (per-step −0.188) on all steps, and −0.157 (per-step −0.106) on steps 10–30%.
- **At the same α:** the shared vector pushes harder (Δmotion 24.4 vs 18.0 at +1, all steps).
- **Reading:** when to steer matters (the step window), but a different direction for each step does not. One vector per block is enough.

**E6, amount of motion (744 videos: Kaggle shards 0–1, A100 shards 2–3).**
- **The prompt edits:** "busy with lots of movement" raised subject motion (motion_obj) by +0.48, the intended way in 6 of 8 videos. "Calm and almost motionless" worked in only 2 of 8.
- **Why "less" cannot be tested:** the unsteered videos are already nearly still (motion_obj 0.02–0.30, median 0.075). min_base 0.2 leaves 1 prompt.
- **Steering raises subject motion at every step window, late steps included:** α +1 gives +1.3 (steps 0–10%), +2.0 (10–30%), +1.2 (30–60%) and +3.5 (60–100%). Speed acted only early. Blocks 15–24 are strongest.
- **Negative α:** −0.5 lowers subject motion by only 0.06–0.08, a floor effect.
- **At "busy"'s level of motion:**
  - steering keeps the scene better: ΔLPIPS −0.43 to −0.51 and ΔDINO +0.26 to +0.36 on all steps (n = 6); ΔLPIPS −0.11 to −0.17 on steps 10–30%;
  - caveat: this is screening (8 prompts, 1 seed, α 0 / 0.5 / 1, interpolated), so it needs a confirmation run with finer α.

**E6, camera take 2: "moves forward" (dolly) vs "static shot" (744 videos, A100).**
- **The vectors are clean:** held-out pair accuracy 1.00 and consistency up to 0.82.
- **The prompt edit works:** it moved the camera forward in 7 of 8 videos (Δcam_zoom +0.10), but changes the scene a lot (LPIPS 0.57).
- **Steering moves the camera forward only with heavy damage:**
  - All steps, α +0.5: +0.72 (LPIPS 0.78, CLIP 21.1 vs 29.8 unsteered).
  - All steps, α +1: +2.6 (LPIPS 0.92, broken).
  - Steps 0–30%, α +1: +0.19 to +0.29 (LPIPS 0.60).
  - Windows that add no forward motion still change the picture (LPIPS 0.4–0.55): the vector carries the "drone shot" look along with the motion.
- **Comparison with the prompt edit, at its level of forward motion:**
  - ΔLPIPS is mostly negative (−0.1 to −0.45), but rests on 1–5 prompts and a coarse α grid, so it is **inconclusive**;
  - the next step is a confirmation run with finer α at the best places, and wording without the style words ("drone shot", "tripod").

**E7, 33 frames (418 videos, complete: Kaggle 351, A100 67).** The main results hold, and H3 is stronger.
- **Prompt edits:** "very fast" worked in 22 of 22 videos, "very slowly" in 13 of 22.
- **H3, steering minus prompt:**

  | Edit | All steps ΔLPIPS | Steps 10–30% ΔLPIPS |
  |---|---|---|
  | "very fast" | −0.335 [−0.374, −0.292] (17 frames: −0.191) | −0.148 [−0.201, −0.105] |
  | "very slowly" | −0.169 | −0.212 |

- **H2:** as at 17 frames, cap is slightly worse than add at matched motion (all steps ΔLPIPS +0.03 to +0.09).
- **Cap as a safety limiter, at the same α (all steps, +1):** warp_err 0.135 vs 0.239 and CLIP 30.2 vs 25.0. Broken rates are 91% vs 100%.
- **The same α pushes harder at 33 frames:** steps 10–30%, +1 add breaks 86% of videos, against 11% at 17 frames. The α scale has to be re-tuned for clip length.

**E7, VBench (2,728 confirmation and shared-vector videos; six prompt-free dimensions).**
- **Steering vs the prompt edit, at the prompt's speed:** no difference in subject or background consistency, aesthetic or imaging quality (intervals include 0). Speeding up by steering is slightly less smooth: motion smoothness −0.008 [−0.011, −0.005] against "very fast".
- **Cap vs add at matched motion:** equal, except at +4 on all steps, where cap is slightly lower (subject consistency −0.012, imaging −1.4).
- **At the same α, cap keeps quality much higher.** All steps, +1:

  | Score | Cap | Add |
  |---|---|---|
  | Smoothness | 0.94 | 0.89 |
  | Aesthetic | 0.49 | 0.44 |
  | Imaging | 34.4 | 29.0 |
  | Subject consistency | 0.90 | 0.86 |

- **Shared vs per-step vectors, at matched motion:** shared is slightly better in imaging (+2.7 to +4.8) and smoothness (+0.007).
- **Reading:** steering's advantage over prompting is keeping the scene (LPIPS/DINO), at equal per-video quality.

## 3 Nov 2026: camera pilot, which camera instruction does the model follow? (kernel `vms-camera-pilot2`, account 2)

68 of 72 videos: 6 held-out camera scenes × 4 instructions, prompt only, seed 0. The last 4 dolly videos were cut off by the 1.3 h budget. The measure is the change pos − neg, per scene.

| Instruction (pos / neg) | Measure | pos | neg | pos − neg | Scenes with pos > neg |
|---|---|---|---|---|---|
| "pans quickly to the left / right" | cam_dx | −0.617 | −0.668 | +0.051 | 4 of 6 |
| "tracking shot, moves sideways to the left / right" | cam_dx | −0.104 | −0.220 | +0.116 | 1 of 6 |
| "slowly zooms in / out" | cam_zoom | −0.100 | −0.129 | +0.030 | 2 of 6 |
| "moves forward through the scene, drone shot" / "static shot … on a tripod" | cam_zoom | +0.214 | −0.017 | **+0.231** | **4 of 4** |

- **Direction is not followed:** "pans quickly" does make the camera move (motion 1.8 vs about 0.3 unsteered), but left and right both pan the same way. Zoom in/out does nothing measurable.
- **Moving forward vs still is followed:** every scene, flow away from the centre +0.06 to +0.49, motion 0.46 vs 0.18.
- **Decision:** the camera direction is recorded again as **dolly** (camera moves forward vs static shot; `configs/dolly.yaml`, target `cam_zoom`), queued on the A100. Pan direction may still work in longer clips: check it in the 81-frame runs.

## 3 Nov 2026: camera direction screening, E6 (kernels `vms-prep-camera`, `vms-screen-camera-a/-b`, account 3)

744 videos: 8 held-out scenes × 1 seed, the speed grid (6 block groups × 5 step windows × α −0.5, +0.5, +1, `add`), plus "the camera pans left" / "pans right" prompt edits. Tables are in `results/combined/vms_out/figures/camera/summary.md`.

**Result: inconclusive, because the model does not follow the pan prompts at 17 frames.**
- **The direction is readable:** held-out pair accuracy 0.87 (0.94 on steps 0–5), consistency 0.42. Speed was 0.73 / 0.50.
- **The model barely pans:** unsteered |cam_dx| averages 0.095 % of width per frame (total motion 0.30).
- **"Pans left" and "pans right" give nearly the same pan:** mean cam_dx +0.029 vs +0.025; the edit moved cam_dx the intended way in 3 and 4 of 8 videos, which is chance.
- **Steering moves cam_dx a little, in the wrong direction:**
  - The change is −0.014 [−0.032, −0.002] over all steering videos, and at most −0.04 (b15–19, all steps, +1). That is about 0.6 % of the frame width over the 16 frame steps.
  - Positive α should move cam_dx up, because pos = "pans left" = content moves right.
  - Only the first 30 % of steps or all steps act; steps 30–100 % do nothing.
  - −0.5 changes nothing.
- **Reading:** the text difference "left/right" is linearly present in the block outputs but is not turned into camera motion, so there is nothing for steering to amplify. Do not report this as "camera steering fails". It is a limit of the base model at 17 frames.
- **Next:** `configs/camera_pilot.yaml` checks which camera instructions the model does follow (pan, tracking shot, zoom, dolly vs tripod). It adds a `cam_zoom` metric (flow away from the frame centre). The camera direction will be recorded again with the instruction that works.

## 2 Nov 2026: confirmation, E3 + E5, final (kernels `vms-confirm`, `vms-confirm2`, `vms-confirm-a`, `vms-confirm-b`)

2,095 of 2,112 videos: held-out prompts 08–29 × seeds 0 and 1, 7 strengths, blocks 15–19 on steps 10–30% and on all steps. The 17 missing videos (prompt 29) are being finished in the E4 runs. No NaNs. Intervals are over prompts. Merged tables are in `results/combined/vms_out/figures/confirm/summary.md`. These numbers supersede the two preliminary entries below.

**H3, steering vs the prompt edit at the prompt's own speed: supported.**

| Edit matched | Place | n | ΔLPIPS | ΔDINO | Δwarp_err | ΔCLIP |
|---|---|---|---|---|---|---|
| "very fast" | all steps | 20 | −0.191 [−0.232, −0.147] | +0.165 [+0.108, +0.231] | +0.006 [+0.004, +0.008] | −0.34 [−1.48, +0.77] |
| "very fast" | steps 10–30% | 19 | −0.110 [−0.145, −0.075] | +0.111 [+0.066, +0.159] | +0.003 [+0.001, +0.005] | −0.05 [−0.77, +0.68] |
| "very slowly" | all steps | 16 | −0.135 [−0.184, −0.091] | +0.126 [+0.088, +0.163] | −0.002 [−0.005, +0.000] | −0.13 [−0.65, +0.46] |
| "very slowly" | steps 10–30% | 15 | −0.137 [−0.184, −0.084] | +0.119 [+0.074, +0.168] | −0.001 [−0.004, +0.001] | −0.01 [−0.84, +0.66] |

- **Scene and glitches:** at the same speed, steering keeps the scene clearly closer to the unsteered video. Speeding up costs slightly more glitches; prompt match is not distinguishable.
- **Prompt edits are unreliable:** "very fast" sped up 35 of 43 videos and "very slowly" slowed only 20 of 43.
- **Subject vs camera, at the prompt's total motion:** subject motion (camera removed) is steering 1.02 vs prompt 1.06 (difference −0.05 [−0.21, +0.11]) on all steps, and 0.77 vs 0.88 (−0.10 [−0.29, +0.07]) on steps 10–30%. Camera speed is 1.63 vs 1.75. Both split motion between subject and camera alike, so "fast = camera pan plus blur" is how Wan represents speed, not a steering artifact.

**H2, capping at matched motion: not supported.**
- **Steps 10–30%:** cap and add are indistinguishable at every target.
- **All steps:** cap has fewer glitches only at +4 (warp_err −0.007 [−0.012, −0.002]). It changes the scene slightly more: LPIPS +0.013 to +0.017 and DINO −0.009 to −0.022, with intervals excluding 0 at +1, +2 and +4.
- **Norm-preserving:** indistinguishable from addition, apart from CLIP +0.06 at small changes on all steps.

**Capping as a safety limiter: supported.** At the same α:

| Place, α | add: Δmotion / warp / DINO / CLIP / broken | cap: Δmotion / warp / DINO / CLIP / broken |
|---|---|---|
| All steps, +1 | +18.0 / 0.111 / 0.49 / 29.4 / 95% [82, 100] | +9.3 / 0.050 / 0.60 / 30.1 / **39% [21, 57]** |
| All steps, +2 | +29.5 / 0.192 / 0.14 / 23.4 / 100% | +14.3 / 0.058 / 0.50 / 29.5 / **64% [48, 80]** |
| Steps 10–30%, +1 | +4.4 / 0.036 / 0.74 / 30.6 / 11% [2, 23] | +2.9 / 0.032 / 0.76 / 30.9 / 16% [5, 30] |
| Steps 10–30%, +2 | +13.9 / 0.064 / 0.60 / 29.5 / 57% [41, 73] | +5.8 / 0.038 / 0.68 / 30.3 / **21% [7, 34]** |

**Claims this supports:**
1. **Steering beats prompting.** A steering direction changes speed far more reliably than rewording the prompt, and at the same speed it preserves the scene much better.
2. **Speed is decided early.** It is set on denoising steps 0–5 (peak 2–3); see the step map.
3. **The cap is a safety limiter.** Range capping does not improve quality at the same speed, but it makes the knob safe to over-turn.

## 1 Nov 2026: confirmation parts 1–2, E3 + E5 (kernels `vms-confirm`, `vms-confirm2`)

1,077 of 2,112 videos: held-out prompts 08–23 on seed 0 and 08–17 on seed 1, all 7 strengths. No NaNs. Intervals are over prompts. The rest (about 18 GPU-hours) runs after the quota reset.

**H3, steering vs the prompt edit at the prompt's own speed.** Supported, and it held up with more data.
- **"Very fast" (13 prompts):** steering on all steps changed the scene less: LPIPS −0.253 [−0.299, −0.202], DINO +0.205 [+0.141, +0.288]. It had slightly more glitches (warp_err +0.004 [+0.003, +0.007]); CLIP is not distinguishable.
- **On steps 10–30%:** LPIPS −0.111, DINO +0.112.
- **"Very slowly" (8 prompts):** LPIPS −0.13 to −0.16, DINO +0.14 to +0.16, warp_err −0.002 to −0.004.
- **The prompt edits often fail.** "Very fast" sped up 17 of 22 videos and "very slowly" slowed only 10 of 22, while the knob always moves speed the intended way.

**H2, capping at matched motion: a trade-off, not a win.** Cap minus add, all steps:
- **Fewer glitches at large speed-ups:** warp_err −0.003 [−0.005, −0.000] at +2 and −0.007 [−0.015, −0.001] at +4.
- **Slightly more scene change at every level:** LPIPS +0.013 to +0.019, DINO −0.014 to −0.034.
- **On steps 10–30%:** no glitch difference, and slightly more scene change.

**Capping as a safety limiter: supported.** At the same α, over-dialling breaks far fewer videos. "Broken" means DINO below 0.5 or warp_err above 4× the unsteered video; `analyze.py`, section "Same strength".

| Place, α | add: Δmotion / warp / DINO / CLIP / broken | cap: Δmotion / warp / DINO / CLIP / broken |
|---|---|---|
| Steps 10–30%, +2 | +11.9 / 0.053 / 0.62 / 29.2 / 47% [28, 69] | +5.5 / 0.036 / 0.69 / 30.1 / **11% [0, 29]** |
| All steps, +1 | +16.3 / 0.110 / 0.50 / 29.2 / 100% | +9.2 / 0.051 / 0.60 / 29.8 / **41%** |
| All steps, +2 | +27.4 / 0.192 / 0.13 / 24.0 / 100% | +14.1 / 0.060 / 0.49 / 29.6 / 79% |

![Butterfly, frames 0/8/16: unsteered; add and cap at α +2 on steps 10–30%; add and cap at α +1 on all steps](img/2026-11-01_cap_vs_add_butterfly.png)

- **What "broken" looks like (one prompt, butterfly):** heavy horizontal motion-blur smear, not noise. The rule matched the eye on all 5 videos checked. The capped α +2 early-step video (DINO 0.57) is a clean fast pan; the plain one (DINO 0.24) is smeared.
- **Qualitative finding:** the model expresses "fast" largely as **camera panning plus motion blur**, not as a faster-moving subject. E6 (the camera and amount-of-motion directions) can help untangle this.
- **Revised claim for capping:** it does not give better quality at the same speed, but it makes the knob safe to over-turn. Too much strength saturates instead of destroying the video.

## 31 Oct 2026: confirmation part 1, E3 + E5, preliminary (`configs/confirm.yaml`, kernel `vms-confirm`)

528 of 2,112 videos: held-out prompts 08–23, seed 0, α {−1, −0.5, +0.5, +1, +2}. Blocks 15–19 on steps 10–30% (place A) and on all steps (place B). Intervals are over prompts. Seed 1, ±0.25 and the remaining prompts are still to come, so read these as directions, not results.

**H3, steering vs the prompt edit at the prompt's own speed: supported so far.** Each method is interpolated at the motion that "very fast" reached for the same prompt.

| Place | Method | n | ΔLPIPS | ΔDINO | Δwarp_err | ΔCLIP |
|---|---|---|---|---|---|---|
| All steps | add | 12 | −0.294 [−0.332, −0.252] | +0.232 [+0.144, +0.345] | +0.004 [+0.001, +0.006] | −0.56 [−2.31, +1.00] |
| Steps 10–30% | add | 12 | −0.120 [−0.153, −0.085] | +0.110 [+0.049, +0.197] | +0.004 [+0.002, +0.006] | −0.68 [−2.18, +0.63] |

At the same speed, steering keeps the scene much closer to the unsteered video than rewording the prompt does. It adds slightly more glitches, and the prompt match is not distinguishable. "Very fast" sped the video up in 12 of 14 prompts; "very slowly" slowed it in only 4 of 14.

**H2, capping vs plain addition at matched motion: not supported so far.** These are paired differences, cap minus add:

| Place | Target | n | Δwarp_err | ΔLPIPS | ΔDINO |
|---|---|---|---|---|---|
| All steps | +2 | 14 | −0.003 [−0.009, +0.002] | +0.031 [+0.005, +0.060] | −0.024 [−0.054, +0.001] |
| All steps | +4 | 13 | −0.008 [−0.018, +0.002] | +0.055 [+0.024, +0.085] | −0.040 [−0.076, −0.003] |
| Steps 10–30% | +2 | 9 | +0.001 [−0.001, +0.004] | +0.013 [+0.003, +0.022] | −0.016 [−0.033, +0.001] |

- Capping does not reduce glitches at matched motion; at most there is a trend at the largest change on all steps.
- It changes the scene slightly *more*. A likely reason: the cap pushes only the tokens below the limit, so the edit is uneven across the frame, whereas addition shifts every token alike.
- Norm-preserving steering is indistinguishable from addition, apart from a small CLIP gain on all steps.

**H1 at matched motion has two sides.**
- For large speed-ups, the early window glitches less (+4: warp 0.034 vs 0.051).
- For small ones, steering all steps keeps the scene better (+0.5: LPIPS 0.11 vs 0.22), plausibly because the early steps set the layout.

## 31 Oct 2026: step map, H1 in detail (`configs/stepmap.yaml`, kernel `vms-stepmap`)

Blocks 15–19 steered two steps at a time. 8 prompts (eval 00–07) × seeds 0 and 1 = 496 videos, no NaNs. Intervals are over prompts.

![Change in motion and in warping error for each two-step window](img/2026-10-31_step_map.png)

| Steps (of 20) | Δmotion at α +1 | Δmotion at α +2 | Δwarp_err at α +2 |
|---|---|---|---|
| 0–1 | +1.44 [+0.65, +2.46] | +2.44 [+1.56, +3.30] | +0.009 |
| **2–3** | **+1.91 [+1.06, +3.08]** | **+4.75 [+3.95, +5.56]** | +0.019 |
| 4–5 | +0.96 [+0.30, +2.01] | +2.70 [+1.16, +4.28] | +0.015 |
| 6–7 | +0.21 [+0.13, +0.29] | +1.67 [+0.42, +3.81] | +0.011 |
| 8–17 | +0.05 to +0.10 | +0.5 to +2.1 (wide intervals) | about +0.010 |
| 18–19 | +0.36 [+0.20, +0.52] | +1.18 [+0.52, +2.18] | **+0.034** |

- **Speed is set on steps 0–5, peaking at steps 2–3.** Two steps there at α +2 add +4.75.
- **From step 6 on, speed barely moves** at α +1.
- **The last two steps add the most glitches for little motion:** that is flicker, not speed.
- Slowing (α −0.5) follows the same shape: −0.4 to −0.5 on steps 0–3, near 0 after step 6.

## 31 Oct 2026: screening, E2 (`configs/screening.yaml`, kernels `vms-screen2` + `vms-screen3`)

728 videos: 8 prompts (eval 00–07), seed 0, plain addition, 6 block groups × 5 step windows × α {−0.5, +0.5, +1}, α split over each group's 5 blocks. No NaNs. Changes are relative to the unsteered video with the same prompt and seed.

By step window (mean over block groups):

| Window (fraction of steps) | Δmotion at +0.5 / +1 | Δwarp_err at +1 | dino_cos at +1 | Δmotion at −0.5 |
|---|---|---|---|---|
| 0.0–0.1 (2 steps) | +0.43 / +0.85 | +0.005 | 0.85 | −0.39 |
| **0.1–0.3 (4 steps)** | **+1.08 / +2.50** | **+0.012** | **0.78** | −0.50 |
| 0.3–0.6 (6 steps) | +0.18 / +0.58 | +0.010 | 0.89 | −0.18 |
| 0.6–1.0 (8 steps) | +0.28 / +1.50 | +0.022 | 0.85 | −0.22 |
| 0.0–1.0 (20 steps) | +4.09 / +11.11 | +0.079 | 0.52 | −0.59 |

Window 0.1–0.3 by block group, at α +1: blocks 0–4 +2.22, 5–9 +2.29, 10–14 +2.55, **15–19 +3.04** (warp +0.013, DINO 0.79), 20–24 +2.98, 25–29 +1.90 (the worst warp, +0.015).

![Change in motion by block group × step window, for each α](img/2026-10-31_screening_effect.png)

What it shows:
- **When matters more than where (H1).** Steps 10–30% give the most speed per glitch: +2.5 for +0.012 warp, about 2× the efficiency of steering all steps (+11.1 for +0.079). From step 6 of 20 onward, steering barely moves speed (+0.6 at 30–60%). The last 40% adds some motion, but with more glitches per unit, which is probably blur and flicker rather than speed.
- **Middle-to-late blocks steer best.** Blocks 15–19 and 20–24 do best; the first and last groups do worst. By contrast, the vectors *separate* fast from slow most cleanly at step 0 in blocks 3–9. Where the signal is easiest to read is not where it is easiest to steer.
- **Slowing is floor-limited.** Most test prompts already give near-static videos (unsteered motion 0.14–0.43 on 5 of 8 prompts), so −0.5 can remove at most that much.

**Decision:** confirmation uses blocks 15–19 on steps 10–30% (place A) and on all steps (place B), on fresh prompts 08–29.

## 31 Oct 2026: smoke test of confirmation paths (`configs/smoke_confirm.yaml`, kernel `vms-smoke-confirm`)

Blocks 10–14, all 20 steps, α +1, held-out prompts 08 and 09 (unsteered motion 0.08 and 0.29). Plain, norm-preserving and capped steering, the text baseline, and the analysis all ran on the GPU with no NaNs.

| Prompt | Method | motion | warp_err | dino_cos | clip |
|---|---|---|---|---|---|
| 08 | add | 12.1 | 0.078 | 0.70 | 32.5 |
| 08 | norm | 8.5 | 0.056 | 0.73 | 32.6 |
| 08 | cap | 3.8 | 0.025 | 0.71 | 30.1 |
| 08 | text α 1 | 0.09 | 0.013 | 0.96 | 31.3 |
| 09 | add | 16.6 | 0.093 | 0.41 | 24.5 |
| 09 | norm | 14.9 | 0.117 | 0.47 | 25.0 |
| 09 | cap | 11.7 | 0.086 | 0.64 | 27.4 |
| 09 | text α 1 | 0.28 | 0.026 | 0.93 | 31.8 |

- **Capping:** the cap limits the overshoot, giving less motion, fewer glitches and more scene kept. Whether that beats plain addition at *matched* motion is the confirmation test (H2).
- **Text baseline:** text-embedding steering at α 1 barely moves motion, so confirmation uses text α 1, 2 and 4.

## 29 Oct 2026: dose test (`configs/dose.yaml`, kernel `vms-dose`)

Blocks 5–9, α split over the 5 blocks, 2 prompts, seed 0, plus the "very slowly" and "very fast" prompts for scale.

Fox prompt ("a fox running through a snowy forest"):

| Condition | motion | warp_err | lpips_mean | dino_cos | clip |
|---|---|---|---|---|---|
| Unsteered | 1.78 | 0.013 | – | – | 34.4 |
| Prompt "very slowly" | 1.18 | 0.011 | 0.39 | 0.86 | 33.9 |
| Prompt "very fast" | 3.69 | 0.014 | 0.47 | 0.83 | 35.5 |
| Early steps (first 30%), α −1 | 0.04 | 0.005 | 0.65 | 0.75 | 33.1 |
| Early, α −0.5 | 0.17 | 0.008 | 0.53 | 0.75 | 32.6 |
| Early, α +0.5 | 3.73 | 0.018 | 0.48 | 0.84 | 35.6 |
| Early, α +1 | 5.41 | 0.020 | 0.53 | 0.79 | 36.6 |
| Early, α +2 | 9.74 | 0.045 | 0.68 | 0.69 | 34.6 |
| All steps, α +1 | 27.6 | 0.080 | 0.59 | 0.47 | 34.0 |
| All steps, α −2 | 0.04 | 0.021 | 1.00 | 0.17 | 30.4 |

![Fox frames 0, 8, 16: unsteered, early α −1, +0.5, +1, +2, "very fast" prompt](img/2026-10-29_dose_fox.png)

What it shows:
- **The knob works and is monotonic on early steps.** Motion goes 0.04 → 0.17 → 1.78 (unsteered) → 3.73 → 5.41 → 9.74 as α goes −1 → +2. Visually, −1 stands the fox still, +0.5 and +1 make it run with a panning camera, and +2 smears the background.
- **α +0.5 on early steps matches the "very fast" prompt.** Motion is 3.73 vs 3.69 and scene similarity is about equal (DINO 0.84 vs 0.83), with a slightly higher CLIP score.
- **Wolf prompt:** the unsteered video is almost static (motion 0.43), and neither the "very fast" nor the "very slowly" prompt changed it (0.33 and 0.35). Steering did: α +1 on early steps gave 6.7 (warp_err 0.035, DINO 0.81). One prompt only, but this is the case where steering would beat prompting (H3).
- **Negative α overshoots.** −0.5 already freezes the video, well below the "very slowly" prompt. Freezing is the over-steering failure that range capping is meant to prevent (H2).
- **All 20 steps are much harsher than the first 30%.** On all steps +1 already smears and −2 destroys the scene. This fits H1: speed is best steered early.
- **Caveat on the screening map:** the step windows contain different numbers of steps (2, 4, 6, 8, 20), so a wider window also means a larger total push. Compare windows at matched damage, not at matched α.

**Decision:** screening uses α −0.5, +0.5 and +1 (`configs/default.yaml`).

## 29 Oct 2026: smoke test (`configs/smoke.yaml`, kernel `vms-smoke`)

Full α = ±2 at **each** of blocks 5–9 or 0–14 on all 20 steps, before the α split existed. Every steered video became noise texture: DINO about 0.02, CLIP 15–19 against 34–36 unsteered, and "motion" 4–34 for both signs, which is flicker. No NaNs, and edit counts were as expected (100 and 300).

![Unsteered fox, then three steered versions: all noise](img/2026-10-29_smoke_full_alpha_noise.png)

**Cause:** each block's output already carries what earlier blocks added, so the full α at k blocks pushes about k·α. **Fix:** α is now the total over a block group, with each block getting α/k (`sweep.alpha_split`, default true).

## 28 Oct 2026: steering vectors (`steer.vectors`, in kernel `vms-screen`)

48 training and 12 held-out pairs, 20 steps × 30 blocks.

- **Cleanest sites (held-out accuracy 0.92–1.00):** mostly **step 0**, then steps 1 and 3, in **blocks 3–9**, with some at blocks 11–22.
- **Size:** |v| = 0.3–1.0 at those sites. The token-mean activation norm is about 22.
- **Calibration** (40 natural videos): the median per-token gap between fast and slow prompts along the speed direction is 1.86 on average.

## 28 Oct 2026: recording and benchmark

- **Benchmark (E0):** 113 s per video with decode, 93 s without, 10.5 GB peak on a T4 in fp16. The sample video is clean.
- **Recording (E1):** 240 runs (60 speed pairs × 2 seeds × fast and slow), all finite. It took 3 h 36 min on T4 x2, and the quota dropped 3 h 44 min, so T4 x2 is charged once per session.
