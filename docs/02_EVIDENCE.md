# Evidence: what the plan rests on

Each claim the proposal depends on, with its source and how well we checked it. Checked as of 27 Oct 2026.

**How sure we are:**

- **Checked (source):** read in the code, config file or paper text itself.
- **Paper (abstract/summary):** taken from the abstract or a structured reading of the paper, not re-derived.
- **Secondary:** from a blog, review or other second-hand source.
- **Estimate:** our own calculation; replace it with a measurement.

## A. Steering in language models

| Claim | Source | How sure |
|---|---|---|
| Adding a mean-difference vector (CAA) to residual activations steers behaviour in Llama 2 | Rimsky / Panickssery et al., [arXiv 2312.06681](https://arxiv.org/abs/2312.06681), ACL 2024 | Paper |
| Single-pair activation addition (ActAdd) steers tone in GPT-2 | Turner et al., [arXiv 2308.10248](https://arxiv.org/abs/2308.10248) | Paper |
| On 500 concepts, prompting beats every steering method; SAE steering is not competitive | AxBench, [arXiv 2501.17148](https://arxiv.org/abs/2501.17148), ICML 2025 | Paper (abstract) |
| A vector that works on average can fail or reverse on individual inputs | Tan et al., [arXiv 2407.12404](https://arxiv.org/abs/2407.12404), NeurIPS 2024 | Paper (abstract) |
| Capping activations along a direction to their normal range cut harmful persona-jailbreak responses by about 50% without hurting capability benchmarks | Anthropic, [Assistant Axis](https://www.anthropic.com/research/assistant-axis), [arXiv 2601.10387](https://arxiv.org/abs/2601.10387), Jan 2026 | Paper (Anthropic page) |
| Steered states are ones no prompt can produce | Mishra et al., [arXiv 2604.09839](https://arxiv.org/abs/2604.09839), Apr 2026 | Paper (abstract) |

## B. Steering in image diffusion models (the crowded neighbour)

| Claim | Source | How sure |
|---|---|---|
| Contrastive vectors on Flux text tokens; early blocks (0–4) and the first step carry most of the effect; one time-independent vector works | SHIFT, [arXiv 2604.09213](https://arxiv.org/abs/2604.09213), Apr 2026 | Paper (structured read) |
| Mean-difference vectors per cross-attention layer and step, with a one-sided projection gate; a reflection variant preserves norms; erasure only, no timestep sweep | CASteer, [arXiv 2503.09630](https://arxiv.org/abs/2503.09630) | Paper (structured read) |
| L2 renormalisation and a binary gate on SANA and SDXL | EquiSteer, [arXiv 2607.01147](https://arxiv.org/abs/2607.01147), Jul 2026 | Paper (search snippet) |
| Per-neuron optimal-transport steering with strength λ ∈ [0, 1]; a constant shift pushes activations out of distribution | AcT, [arXiv 2410.23054](https://arxiv.org/abs/2410.23054), ICLR 2025 | Paper |
| SAE steering pushes 18.8–83.7% of activations out of their normal distribution; artifact rate 43–61% against 1–2% for the base model | Look But Don't Touch, [arXiv 2606.31699](https://arxiv.org/abs/2606.31699), ECCV 2026 | Paper (structured read) |
| Linear steering on Flux reaches the attribute only by leaving the image distribution (FID 47.9 vs 28.6 for a non-linear method) | KANSteer, [arXiv 2610.06945](https://arxiv.org/abs/2610.06945), Oct 2026 | Paper (search summary) |
| Ungated linear steering corrupts benign images; "safety is often a byproduct of image corruption" | CAT, [arXiv 2603.03163](https://arxiv.org/abs/2603.03163), Mar 2026 | Paper (structured read) |
| Gating steering to late steps matters for monotonic control (U-Net) | SteeringDiffusion, [arXiv 2605.01653](https://arxiv.org/abs/2605.01653), May 2026 | Paper (structured read) |

**What this means for us:** bounding and norm-preservation ideas exist for images. Range-capping as such (clamping h·u to its natural range) does not appear in any image or video paper we found.

## C. Video models: what exists

| Claim | Source | How sure |
|---|---|---|
| Feedback-controlled (LQR) activation steering of Wan2.1 14B and HunyuanVideo for safety and colour; steering video tokens alone oversteers more easily; about 90 H100-hours; no plain CAA baseline | LA-LQR, [arXiv 2606.04775](https://arxiv.org/abs/2606.04775), Jun 2026 | Paper (structured read) |
| Motion concepts ("kick") erased in Wan2.1 1.3B; scaling temporal RoPE toward zero makes videos nearly static | MUTE, [arXiv 2609.36832](https://arxiv.org/abs/2609.36832), Sep 2026 | Paper (structured read) |
| Steering "massive activation" dimensions in Wan 1.3B (layer 9, dim 1188) in the first 20 of 50 steps improves coherence; dynamic degree drops slightly (45.15 to 43.64) | STAS, [arXiv 2603.17825](https://arxiv.org/abs/2603.17825), Mar 2026 | Paper (structured read) |
| Sparse-autoencoder erasure in HunyuanVideo and CogVideoX | EraseSAE, [arXiv 2609.03629](https://arxiv.org/abs/2609.03629), ECCV 2026 | Paper (search) |
| Motion is decided early: about the first 5% of steps in CogVideoX, about 30% in ModelScope and Latte | [arXiv 2512.22175](https://arxiv.org/abs/2512.22175) | Paper (structured read) |
| Even the best video model scores 47.7% on VideoPhy-2's hard set; models struggle with conservation laws | VideoPhy-2, ICLR 2026 | Paper (abstract) |

## D. Facts about our model and tools

| Claim | Source | How sure |
|---|---|---|
| Wan2.1-T2V-1.3B: 30 blocks, 12 heads × 128 = 1,536 hidden, text dim 4,096, patch (1, 2, 2), 16 latent channels | [`transformer/config.json`](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B-Diffusers/blob/main/transformer/config.json) | Checked (source) |
| Scheduler: UniPC, flow_shift 3.0, flow prediction | [`scheduler/scheduler_config.json`](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B-Diffusers/blob/main/scheduler/scheduler_config.json) | Checked (source) |
| File sizes: text encoder 22.7 GB, transformer 5.7 GB, VAE 0.5 GB (28.9 GB total) | Hugging Face API file listing | Checked (source) |
| Each step runs the prompt (cond) pass first, then the negative (uncond) pass; noise = uncond + g·(cond − uncond) | diffusers `pipeline_wan.py` (main branch) | Checked (source) |
| Each block returns a plain tensor of shape (batch, tokens, 1536); tokens are ordered frame by frame (frame, height, width) | diffusers `transformer_wan.py` | Checked (source) |
| With `prompt_embeds` and `negative_prompt_embeds` given, the pipeline never calls the text encoder; the pipeline can be built without it | diffusers `pipeline_wan.py` | Checked (source) |
| Wan zero-pads text features after the real tokens, to 512 | diffusers `_get_t5_prompt_embeds` | Checked (source) |
| Official minimum VRAM 8.19 GB; about 4 minutes for a 5 s 480p clip on an RTX 4090 | [Model card / Replicate](https://replicate.com/wan-video/wan-2.1-1.3b) | Secondary |
| Wan 1.3B runs well in fp16 | [ComfyUI blog](https://blog.comfy.org/i/158757892/wan-in-fp) | Secondary |
| T4: 16 GB, no native bf16, no FlashAttention-2 | NVIDIA specs (Turing, compute capability 7.5) | Checked (general knowledge) |
| Kaggle gives about 30 GPU-hours a week, with a T4 x2 option | Kaggle | Secondary; check in your account |
| VBench can score your own videos on subject consistency, background consistency, motion smoothness, dynamic degree, aesthetic and imaging quality | [VBench repo](https://github.com/Vchitect/VBench) | Paper (structured read) |
| VBench consistency scores get worse as motion increases, so compare at matched motion | VBench and VBench-2.0 papers | Paper (structured read) |

## E. The gap: search log

Three independent literature passes ran on 27 Oct 2026, using web search plus reading of arXiv HTML full texts. Example queries:

- "activation steering diffusion transformer timestep layer sweep"
- "activation capping OR projection capping diffusion 2026"
- "steering vectors DiT PixArt SANA layer timestep selection"
- "steering vectors motion video diffusion"
- "sparse autoencoder video diffusion transformer interpretability"
- "training-free motion control video diffusion"
- "Wan 1.3B activation steering"

**Found, and how we differ:**

| Their work | Our work |
|---|---|
| LA-LQR: safety and colour, large models, learned controller | Motion, small model, plain vectors plus maps |
| MUTE: erasure | Continuous control |
| STAS: coherence | Attributes |
| EraseSAE: erasure with SAEs | Contrastive addition |
| CASteer, EquiSteer, AcT, KANSteer: bounded or non-linear steering in images | Range-capping in video, at matched motion |

**Not found anywhere:**

1. Contrastive vectors for continuous temporal attributes (speed, amount of motion, camera direction).
2. A block × step map of motion in Wan 1.3B.
3. Steering methods compared at matched motion.
4. Range-capped steering in any image or video diffusion model.

**Caveat:** the field moves monthly and search tools miss papers. Re-run these queries on arXiv and Semantic Scholar before writing the paper.

## F. Estimates to replace with measurements

| Estimate | Basis | Replace with |
|---|---|---|
| About 1 min per clip at 480 × 832, 17 frames, 20 steps on a T4; 2–3 min at 33 frames | FLOP scaling from the 4090 figure | `python -m steer.bench` (E0) |
| About 75 GPU-hours in total | Clip counts × estimate above | E0 result × clip counts in [03_RESOURCES.md](03_RESOURCES.md) |
| 1–3 hours to encode all prompts on the laptop CPU | Model size; short prompts | The timing printed by `steer.text_cache` |
