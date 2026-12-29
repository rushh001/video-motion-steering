# Summary: cogx_pan_reg_confirm

216 videos.

## Largest changes in cam_dx

| family   | layers   | window   |   alpha |   n |   d_cam_dx |   d_warp |   lpips |   clip |
|:---------|:---------|:---------|--------:|----:|-----------:|---------:|--------:|-------:|
| add      | b15-19   | 0.1-0.3  |  -6.000 |  24 |     -2.318 |   -0.011 |   0.699 | 27.388 |
| add      | b15-19   | 0.1-0.3  |  -4.000 |  24 |     -1.614 |    0.001 |   0.561 | 29.580 |
| add      | b15-19   | 0.1-0.3  |   6.000 |  24 |      1.114 |   -0.012 |   0.661 | 24.601 |
| add      | b15-19   | 0.1-0.3  |   4.000 |  24 |      0.671 |   -0.000 |   0.525 | 27.220 |
| add      | b15-19   | 0.1-0.3  |  -2.000 |  24 |     -0.483 |    0.001 |   0.360 | 30.427 |
| add      | b15-19   | 0.1-0.3  |   2.000 |  24 |      0.263 |    0.001 |   0.336 | 29.855 |

## Per family (mean and 95% bootstrap interval)

| family | n | change in cam_dx | warping error | LPIPS vs unsteered | CLIP |
|---|---|---|---|---|---|
| add | 144 | -0.394 [-0.799, 0.003] | 0.025 [0.015, 0.036] | 0.524 [0.433, 0.599] | 28.179 [26.497, 29.598] |
| base | 24 | 0.000 [0.000, 0.000] | 0.028 [0.017, 0.039] | n/a | 30.946 [29.533, 32.592] |
| prompt_neg | 24 | -1.770 [-3.194, -0.663] | 0.023 [0.014, 0.033] | 0.425 [0.331, 0.506] | 29.666 [27.277, 32.074] |
| prompt_pos | 24 | -0.687 [-1.251, -0.070] | 0.023 [0.013, 0.035] | 0.415 [0.323, 0.496] | 29.012 [26.135, 31.712] |

## Matched motion (H2)

Each method's metrics where its alpha curve reaches the same camera pan, + = pans left (% width / frame): the unsteered value plus +x, or minus x. n = prompts. Paired differences use the videos where both methods reach the target.

| place | target | family | n | warp_err | LPIPS | DINO | CLIP |
|---|---|---|---|---|---|---|---|
| b15-19 w0.1-0.3 | +0.25 | add | 12 | 0.032 [0.020, 0.045] | 0.317 [0.216, 0.427] | 0.735 [0.639, 0.823] | 29.768 [27.755, 31.556] |
| b15-19 w0.1-0.3 | +0.5 | add | 11 | 0.032 [0.019, 0.046] | 0.399 [0.302, 0.500] | 0.641 [0.526, 0.738] | 28.766 [26.812, 30.436] |
| b15-19 w0.1-0.3 | +1 | add | 9 | 0.029 [0.016, 0.043] | 0.456 [0.319, 0.600] | 0.585 [0.485, 0.697] | 27.932 [25.708, 30.180] |
| b15-19 w0.1-0.3 | +2 | add | 6 | 0.033 [0.017, 0.048] | 0.489 [0.300, 0.678] | 0.528 [0.320, 0.728] | 28.235 [25.284, 30.672] |
| b15-19 w0.1-0.3 | -0.25 | add | 9 | 0.028 [0.017, 0.042] | 0.251 [0.182, 0.330] | 0.827 [0.765, 0.882] | 31.030 [30.011, 31.755] |
| b15-19 w0.1-0.3 | -0.5 | add | 9 | 0.030 [0.017, 0.045] | 0.360 [0.273, 0.463] | 0.758 [0.681, 0.829] | 30.754 [29.655, 31.592] |
| b15-19 w0.1-0.3 | -1 | add | 9 | 0.031 [0.016, 0.048] | 0.447 [0.359, 0.550] | 0.689 [0.602, 0.770] | 30.333 [29.091, 31.415] |
| b15-19 w0.1-0.3 | -2 | add | 6 | 0.027 [0.016, 0.038] | 0.574 [0.439, 0.685] | 0.562 [0.440, 0.686] | 30.213 [28.729, 31.842] |

## Steering vs the prompt edit at the prompt's own speed (H3)

Each method interpolated at the motion that "very fast" (prompt_pos) or "very slowly" (prompt_neg) reached for the same prompt and seed, minus the prompt edit's own metrics. Negative ΔLPIPS and positive ΔDINO mean steering kept the scene better.

| edit | place | family | n | Δwarp_err | ΔLPIPS | ΔDINO | ΔCLIP |
|---|---|---|---|---|---|---|---|
| prompt_neg | b15-19 w0.1-0.3 | add | 8 | -0.004 [-0.008, -0.000] | 0.055 [-0.089, 0.186] | -0.001 [-0.146, 0.106] | -1.069 [-2.443, 0.239] |
| prompt_pos | b15-19 w0.1-0.3 | add | 4 | 0.020 [0.009, 0.031] | 0.067 [0.035, 0.094] | -0.151 [-0.237, -0.066] | -2.191 [-5.872, 0.260] |

Videos where the prompt edit moved cam_dx the intended way: prompt_neg 16 of 24, prompt_pos 5 of 24

## Same strength: what over-dialling does

Broken: DINO below 0.5 or warping error above 4x the unsteered video's. n = prompts.

| place | alpha | family | n | change in cam_dx | warp_err | DINO | CLIP | broken |
|---|---|---|---|---|---|---|---|---|
| b15-19 w0.1-0.3 | +2 | add | 12 | 0.263 [0.057, 0.538] | 0.028 [0.019, 0.038] | 0.749 [0.687, 0.804] | 29.855 [28.395, 31.375] | 0.042 [0.000, 0.125] |
| b15-19 w0.1-0.3 | +4 | add | 12 | 0.671 [0.102, 1.255] | 0.028 [0.017, 0.039] | 0.545 [0.472, 0.619] | 27.220 [25.326, 28.898] | 0.375 [0.167, 0.583] |
| b15-19 w0.1-0.3 | +6 | add | 12 | 1.114 [0.687, 1.616] | 0.016 [0.012, 0.020] | 0.405 [0.323, 0.494] | 24.601 [23.020, 26.207] | 0.667 [0.458, 0.833] |

