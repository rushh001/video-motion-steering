# References

Most relevant first within each group. "Why it matters" says what the plan takes from each one.

## Must read before running

| Paper | Why it matters |
|---|---|
| [Motion encoding in timesteps](https://arxiv.org/abs/2512.22175) | Motion is decided in early denoising steps; the basis of H1 |
| [MUTE](https://arxiv.org/abs/2609.36832) (Sep 2026) | Closest work on Wan 1.3B: motion erasure; RoPE scaling makes videos static |
| [STAS](https://arxiv.org/abs/2603.17825) (Mar 2026) | Steering inside Wan 1.3B; shows which layers and steps matter for coherence |
| [LA-LQR](https://arxiv.org/abs/2606.04775) (Jun 2026) | The main video-steering paper: contrastive pairs, per-step and per-layer signals, VBench metrics |
| [CASteer](https://arxiv.org/abs/2503.09630) | Mean-difference steering per layer and step in images; projection gating |
| [EquiSteer](https://arxiv.org/abs/2607.01147) | Norm-preserving steering, our "norm" method |
| [AcT](https://arxiv.org/abs/2410.23054) (ICLR 2025) | Bounded optimal-transport steering; the closest idea to capping |
| [Look But Don't Touch](https://arxiv.org/abs/2606.31699) (ECCV 2026) | Why steering causes artifacts (out-of-distribution activations) |
| [KANSteer](https://arxiv.org/abs/2610.06945) (Oct 2026) | Linear steering leaves the image distribution; a non-linear fix |
| [SHIFT](https://arxiv.org/abs/2604.09213) | "One time-independent vector is enough" for Flux; tested by H4 |
| [Assistant Axis](https://arxiv.org/abs/2601.10387) | Activation capping in LLMs; the idea we transfer |

## Steering foundations (language models)

- [CAA: Steering Llama 2 via Contrastive Activation Addition](https://arxiv.org/abs/2312.06681)
- [ActAdd: Steering Language Models With Activation Engineering](https://arxiv.org/abs/2308.10248)
- [Representation Engineering](https://arxiv.org/abs/2310.01405)
- [AxBench](https://arxiv.org/abs/2501.17148): prompting beats steering on quality
- [Tan et al., reliability of steering vectors](https://arxiv.org/abs/2407.12404)
- [Steered LLM Activations are Non-Surjective](https://arxiv.org/abs/2604.09839)
- [Steer Like the LLM](https://arxiv.org/abs/2605.03907) (ICML 2026)

## Image diffusion steering

- [RASteer](https://arxiv.org/abs/2610.01969)
- [Semantic Steering for MM-DiT](https://arxiv.org/abs/2608.12829)
- [SafeDIG](https://arxiv.org/abs/2605.30049)
- [CAT: Conditioned Activation Transport](https://arxiv.org/abs/2603.03163)
- [DSAS](https://arxiv.org/abs/2512.03661)
- [LinEAS](https://arxiv.org/abs/2503.10679)
- [SteeringDiffusion](https://arxiv.org/abs/2605.01653)
- [Concept Steerers](https://arxiv.org/abs/2501.19066)
- [NA-RFM, steering unconditional diffusion](https://arxiv.org/abs/2602.11395) (ICML 2026)
- [Concept Sliders](https://arxiv.org/abs/2311.12092), [h-space / Asyrp](https://arxiv.org/abs/2210.10960)
- [Shabalin et al., Flux SAEs](https://arxiv.org/abs/2505.24360)

## Video models, motion and evaluation

- [Wan 2.1 technical report](https://arxiv.org/abs/2503.20314)
- [Wan2.1-T2V-1.3B-Diffusers model card](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B-Diffusers)
- [EraseSAE](https://github.com/HiDream-ai/EraseSAE) (ECCV 2026)
- [Facchiano et al., video unlearning with a refusal vector](https://arxiv.org/abs/2506.07891)
- [IMAP / GramCol, motion saliency in video DiTs](https://arxiv.org/abs/2603.02919)
- [Slider: text-embedding steering](https://arxiv.org/abs/2603.17998)
- [FlowMo](https://arxiv.org/abs/2506.01144) and [DiTFlow](https://arxiv.org/abs/2412.07776): training-free motion control
- [MotionEcho](https://arxiv.org/abs/2506.19348): distilled models break motion control
- [VBench](https://github.com/Vchitect/VBench) and [VBench paper](https://arxiv.org/abs/2311.17982); [VBench-2.0](https://arxiv.org/abs/2503.21755)
- [VideoPhy-2](https://iclr.cc/virtual/2026/poster/10010425)
- [RAFT optical flow (torchvision)](https://pytorch.org/vision/stable/models/raft.html)

## Practical notes

- [ComfyUI: Wan in fp16](https://blog.comfy.org/i/158757892/wan-in-fp)
- [Activation Steering in 2026: A Practitioner's Field Guide](https://subhadipmitra.com/blog/2026/activation-steering-field-guide/)
