# Related-work and venue check, 8 Dec 2026

An automated literature check: about 35 web searches, arXiv abstracts, and full texts of the closest papers. Not yet checked: arXiv listings directly, and OpenReview (ICLR 2027 submissions, decisions due 16 Dec 2026). How each paper was checked: **F** full text read, **A** abstract read, **S** search snippet only. Confirm every arXiv id and claim before citing it.

**Bottom line:** none of our seven claims is scooped. Kneifl et al. (2610.03154) is the closest prior work for pan direction and must be cited and contrasted. That a single shared vector is enough (C1's last part) is already shown for images (SHIFT v2), so it becomes a minor result.

## New or missed papers

| Paper | arXiv id, date | What it claims | Our claims (numbered as in the novelty brief, see the list below) | Overlap | Checked |
|---|---|---|---|---|---|
| Kneifl et al., *Does Physics Live in the Activations?* | 2610.03154, 2 Oct 2026 | Simulator speed and direction are readable linearly, early in denoising, in Wan2.1-I2V-14B, CogVideoX-1.5 and Open-Sora 2.0. Directions fitted on the simulator labels flip a rolling ball's direction (Wan 45% of clips vs 30% by prompt). Applied with SLERP at one block in the first quarter of steps. A single pooled vector does not steer: it needs one per token. Project page: a probe direction flips 17%, a direction trained to steer 83%; a v2 looks likely | 6, 2 | **Partly overlaps (closest)** | F (v1) |
| Li et al., *Why Do Video Diffusion Models Violate Physics?* | 2609.23658, 20 Sep 2026 | Wan2.1-T2V-1.3B: motion paths form by about step 5 of 50; attribution patching per layer and step finds the motion-planning heads; fix by rescaling RoPE in the first 5 steps | 2, 5 | Partly | A + F (part) |
| THAW, *Frozen by the Mean* | 2611.28762, 21 Nov 2026 | Training-free guidance applied in an early window, with a dose setting, raises motion. Tested on Wan2.1-1.3B and 14B, CogVideoX, LTX and Hunyuan-1.5. Steps 0–2 hold most of the gain | 1, 2, 5 | Partly | A + F (part) |
| TokenDial (SIGGRAPH Asia 2026) | 2603.27520, v2 4 Sep 2026 | Learned additive token offsets after DiT blocks act as continuous sliders, including "speed" (optical-flow-scaling loss, 300 training steps). Transfers to Wan2.1-T2V-1.3B; beats Concept Sliders and FreeSliders on content preservation | 1 | Partly (needs training) | A + F |
| Wang et al., *Causal Writability* | 2609.15980, 14 Sep 2026 | Wan 1.3B fine-tuned on a toy spring task: a low-dimensional edit restores the oscillation speed. It stops working past a depth boundary, and too much gain overshoots | 1, 2, 6 | Related | A + F |
| REINS (Kundu et al.) | 2606.17257, 15 Jun 2026 | One safety direction across 9 video DiTs, including Wan2.1. It steers best at about 50% depth, although the signal keeps growing with depth | 2, 6 | Related | A |
| Esmati et al., *Invisible Hand of Physics* | 2606.05328, v2 9 Oct 2026 | Physical plausibility is decodable from DiT states. What can be read and what has a causal effect separate across depth | 2 | Related | A |
| Verdini et al., speaking-rate steering in TTS (SLT 2026) | 2609.33810, 27 Sep 2026 | A speed axis in TTS. Clamping the projection stays stable where additive steering breaks at the extremes. Rate is readable at every depth but steerable only at mid depth | 4, 2, 1 | **Partly, other modality (closest prior for capping)** | A |
| Arbour et al., *Neyman Orthogonal Activation Steering* | 2610.33217, 23 Oct 2026 | Steering methods as estimates of the gradient of an outcome regression, extended to continuous measured outcomes (LLMs) | 6 (framing) | Partly | A |
| Meral et al., *RL Post-Training in DiTs Is Activation Steering* | 2611.26627, 19 Nov 2026 | Fixed, input-independent vectors recover 90–112% of RL gains in image and video models | 3 | Related | A |
| Steer2Flow | 2611.41195, 30 Nov 2026 | Motion heads in HunyuanVideo show the motion direction after 15% of denoising | 2 | Related | A |
| Krzus, blog post (not arXiv) | 29 Aug 2026 | A ridge-regression motion direction in Wan2.1-T2V-1.3B; not monotonic in α | 1, 6 | Related (informal) | page |
| Semantic Steering for MM-DiT | 2608.12829, Aug 2026 | One vector built at t = 0.5 and reused at every step (images) | 3 | Related | S |
| MotionCFG (NeurIPS 2026) | 2603.14073, v2 10 Nov 2026 | Guidance along the motion part of the text embedding, early steps only | 1, 5 | Related | S |
| Musa et al.; Alam (CVPR 2026 workshop) | 2609.01551; 2605.24322 | Camera motion readable at 60–70% depth in V-JEPA 2 and VideoMAE, with spline or probe steering. Both are video encoders, not generators | 6 | Related | A; S |

**New versions:**
- **SHIFT v2 (31 Oct 2026)** now stresses that one time-independent vector is enough, and that early steps matter most (images).
- **STAS v2** (Aug 2026); **MUTE** accepted to ACM MM 2026; **Look But Don't Touch** accepted to ECCV 2026. No change to their claims.

## Verdict per claim

The numbers follow the novelty brief: 1 speed knob vs rewording, 2 layer × step map and read vs steer, 3 shared vector, 4 capping, 5 amount of motion at any step, 6 pan from outcome regression, 7 transfer to 14B.

1. **Partly covered** by TokenDial (a trained speed slider on Wan 1.3B) and by THAW and MotionCFG (amount of motion through guidance). Still new: a training-free mean-difference speed knob, and the matched-speed comparison with rewording.
2. **Partly covered.** "Motion is set early" is shown by Li et al. (same model), THAW and 2512.22175. "Read and steer peak in different places" is shown by REINS, the TTS paper, Esmati et al. and Kneifl et al. **New:** the full layer × step map of where speed can be *steered*. Present read vs steer as agreeing with their findings.
3. **Largely covered for images** (SHIFT v2). A minor result for video.
4. **Partly covered:** the TTS clamping paper, and capping in the Assistant Axis paper. **New:** no range-capping in diffusion or video models was found. The honest "no better at matched motion" finding is an asset.
5. **Still novel.** We must discuss THAW, whose motion gain sits in steps 0–2, against our "amount of motion steers at any step".
6. **Partly covered by Kneifl et al.** **New:** camera pan in text-to-video; regression on optical flow with total motion held fixed; the failure of the prompt-contrast vector; and one pooled vector that works, where Kneifl et al. report that pooled vectors fail. Cite Neyman Orthogonal Steering for the regression framing.
7. **Still novel but minor.** LA-LQR and Kneifl et al. already steer Wan2.1-14B.

## Baselines a reviewer may expect

- **Speed and amount of motion:**
  - **TokenDial**, trained offsets: the strongest comparison for the speed knob. Code is linked from its project page; whether it is released is unconfirmed.
  - **THAW**, training-free, on Wan 1.3B and 14B. Code not found.
  - **MotionCFG**. Code unknown.
  - **FlowMo** (2506.01144): coherence, not speed. Code available.
  - **Enhance-A-Video** (2502.07508).
  - **Sliders:** Concept Sliders (2311.12092), Text Slider (2509.18831), FreeSliders (2511.00103).
- **Motion transfer**, which needs a reference video: DiTFlow (2412.07776), MotionClone (2406.05338), MOFT (2405.14864), MotionMaster (2404.15789).
- **Camera control**, which needs a camera path or a guide video: CamProbe (2605.14815), GibbsLens (2605.11871), QWERTY (2607.01869), DreamTour (2611.33378), Time-to-Move (2511.08633). Our knob needs only a sign and a strength, so these differ in their inputs. Cite them; don't run them.
- **Evaluation:** MechVerse (2605.14843) has motion-speed and motion-direction categories.

## Venues

| Venue | Deadline | Notes | Confirmed |
|---|---|---|---|
| **ICML 2027** | Abstract **14 Jan 2027**, full paper **22 Jan 2027** (AoE) | 8 pages + unlimited references and appendix; AI-disclosure statement required; Rio de Janeiro, 31 Jul – 6 Aug 2027 | Yes (official call) |
| ICLR 2027 workshops | Suggested paper deadline 1 Feb 2027 | Workshop list not found yet | Partly |
| ICCV 2027 | About 5–8 Mar 2027 (estimate) | Hong Kong | No |
| NeurIPS 2027 | Probably early May 2027 (estimate) | | No |
| CVPR 2027 workshops | Probably Mar–Apr 2027 | | No |

## To do before writing related work

- Check OpenReview for ICLR 2027 submissions on video steering (decisions 16 Dec 2026).
- Watch for a v2 of Kneifl et al. (2610.03154).
- Read in full: Kneifl et al., THAW, TokenDial, Li et al., Verdini et al.

## Addendum, 16 Dec 2026: references verified, ICLR 2027 submissions checked

**References.** All 20 arXiv ids from this check resolve to real papers. Titles and authors in `paper/refs.bib` now
come from the arXiv API. What the draft says about each paper was checked against its abstract, and for Kneifl et
al., SHIFT, LA-LQR, TokenDial and THAW against the full text. Three statements were wrong or unsupported and were
changed in `paper/main.tex`:

- SHIFT does not say that early steps matter most. It says one vector computed at the first denoising step does as
  well as per-step vectors (Flux).
- KANSteer is about curved concept trajectories, not about out-of-distribution artifacts.
- TokenDial's training cost is not stated in the paper; "a short training run" was removed.

Confirmed from the full text: Kneifl et al. use image-to-video models (Wan 2.1 14B, CogVideoX-1.5, Open-Sora 2.0),
flip a rolling ball's direction in 31-45% of cases with one direction per token, and state that pooled directions
do not steer. LA-LQR uses Wan2.1-14B and HunyuanVideo-1.5 for safety and for the colour red.

**ICLR 2027 submissions** (OpenReview search API, 8 queries, 465 submissions returned, read by title and abstract).
None scoops the claims. One must be discussed and is now cited:

- *What Controls Motion in Video Diffusion Models? A Mechanistic Study* (anonymous, forum id `qNlTOjapWX`). One
  shared vector at every position does not rotate a ball's trajectory; a vector that varies across positions does;
  the control runs through a few conditioning-related attention heads; "the same pattern holds on the pretrained
  Wan2.1-1.3B". This agrees with Kneifl et al. and is about the direction of one object. Our pooled vectors steer
  clip-wide attributes (speed, amount of motion, camera pan). The paper now states this difference.

Related but not cited: *TunerDiT* (`Eskm0qNTFW`, a turning point in denoising where the prompt's effect moves from
layout to detail), *Steering Physics in Video World Models* (`7RvZXo8a2W`, V-JEPA 2, not a diffusion model),
*Steering Video Diffusion Transformers with Massive Activations* (`p0Bgmabr6m`, the STAS paper already cited) and
Kneifl et al. (`K2bz5SudPr`, already cited).
