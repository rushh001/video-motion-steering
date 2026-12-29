# TokenDial motion slider (third-party)

`motion.safetensors` is the pretrained TokenDial motion slider released with

> Z. Liu, P. Schaldenbrand, Y. Li, L. Mai, A. Mahapatra, C. Ham, J. Oh, J.-H. Wang.
> TokenDial: Continuous Attribute Control for Text-to-Video Generation in Visual Dial Space.
> ACM Transactions on Graphics (SIGGRAPH Asia), 2026. arXiv:2603.27520.

It was copied unchanged from https://github.com/ariannaliu/TokenDial (commit `df70166`, `checkpoints/motion.safetensors`),
which is released under the Apache License 2.0 (`LICENSE` and `NOTICE` here are that repository's files).

The file holds one tensor, `rgb_token` (30 x 1536, bf16): one vector per block of Wan2.1-T2V-1.3B. `steer/tokendial.py`
applies it inside our diffusers pipeline the way the reference code does (see that file's docstring). We use it only
as a baseline for the speed experiments.
