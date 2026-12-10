# Summary: pan_free

360 videos.

## Largest changes in cam_dx

| family   | layers   | window   |   alpha |   n |   d_cam_dx |   d_warp |   lpips |   clip |
|:---------|:---------|:---------|--------:|----:|-----------:|---------:|--------:|-------:|
| add      | b15-19   | 0.1-0.3  |   1.000 |  40 |      0.527 |   -0.000 |   0.502 | 30.762 |
| add      | b15-19   | 0.1-0.3  |   1.500 |  40 |      0.417 |   -0.000 |   0.635 | 29.617 |
| add      | b15-19   | 0.1-0.3  |  -1.500 |  40 |     -0.271 |   -0.006 |   0.532 | 28.980 |
| add      | b15-19   | 0.1-0.3  |   0.500 |  40 |      0.210 |    0.000 |   0.335 | 30.922 |
| add      | b15-19   | 0.1-0.3  |  -1.000 |  40 |     -0.208 |   -0.005 |   0.430 | 30.161 |
| add      | b15-19   | 0.1-0.3  |  -0.500 |  40 |     -0.074 |   -0.002 |   0.295 | 30.672 |

## Per family (mean and 95% bootstrap interval)

| family | n | change in cam_dx | warping error | LPIPS vs unsteered | CLIP |
|---|---|---|---|---|---|
| add | 240 | 0.100 [-0.069, 0.245] | 0.011 [0.009, 0.013] | 0.455 [0.410, 0.491] | 30.186 [28.914, 31.565] |
| base | 40 | 0.000 [0.000, 0.000] | 0.013 [0.010, 0.016] | n/a | 31.194 [29.689, 32.725] |
| prompt_neg | 40 | 0.008 [-0.261, 0.197] | 0.012 [0.010, 0.015] | 0.369 [0.325, 0.412] | 30.294 [28.861, 31.750] |
| prompt_pos | 40 | 0.206 [0.048, 0.388] | 0.013 [0.010, 0.016] | 0.358 [0.309, 0.406] | 29.906 [28.526, 31.289] |

## Matched motion (H2)

Each method's metrics where its alpha curve reaches the same camera pan, + = pans left (% width / frame): the unsteered value plus +x, or minus x. n = prompts. Paired differences use the videos where both methods reach the target.

| place | target | family | n | warp_err | LPIPS | DINO | CLIP |
|---|---|---|---|---|---|---|---|
| b15-19 w0.1-0.3 | +0.25 | add | 20 | 0.014 [0.011, 0.017] | 0.333 [0.279, 0.388] | 0.860 [0.826, 0.897] | 31.061 [29.583, 32.585] |
| b15-19 w0.1-0.3 | +0.5 | add | 13 | 0.015 [0.012, 0.019] | 0.433 [0.377, 0.484] | 0.779 [0.726, 0.836] | 32.075 [30.227, 34.020] |
| b15-19 w0.1-0.3 | +1 | add | 3 | 0.014 [0.012, 0.019] | 0.408 [0.348, 0.448] | 0.780 [0.728, 0.862] | 29.337 [26.681, 31.094] |
| b15-19 w0.1-0.3 | +2 | add | 1 | 0.013 [0.013, 0.013] | 0.484 [0.484, 0.484] | 0.790 [0.790, 0.790] | 30.901 [30.901, 30.901] |
| b15-19 w0.1-0.3 | -0.25 | add | 8 | 0.014 [0.011, 0.018] | 0.318 [0.228, 0.403] | 0.846 [0.766, 0.908] | 30.842 [29.608, 32.483] |
| b15-19 w0.1-0.3 | -0.5 | add | 4 | 0.016 [0.012, 0.021] | 0.365 [0.233, 0.529] | 0.821 [0.697, 0.920] | 30.624 [28.569, 33.023] |
| b15-19 w0.1-0.3 | -1 | add | 3 | 0.013 [0.009, 0.020] | 0.415 [0.188, 0.549] | 0.788 [0.613, 0.908] | 27.022 [26.433, 27.569] |
| b15-19 w0.1-0.3 | -2 | add | 1 | 0.017 [0.017, 0.017] | 0.376 [0.376, 0.376] | 0.688 [0.688, 0.688] | 27.316 [27.316, 27.316] |

## Steering vs the prompt edit at the prompt's own speed (H3)

Each method interpolated at the motion that "very fast" (prompt_pos) or "very slowly" (prompt_neg) reached for the same prompt and seed, minus the prompt edit's own metrics. Negative ΔLPIPS and positive ΔDINO mean steering kept the scene better.

| edit | place | family | n | Δwarp_err | ΔLPIPS | ΔDINO | ΔCLIP |
|---|---|---|---|---|---|---|---|
| prompt_neg | b15-19 w0.1-0.3 | add | 11 | -0.000 [-0.002, 0.001] | -0.235 [-0.292, -0.173] | 0.165 [0.111, 0.223] | -1.129 [-3.161, 0.355] |
| prompt_pos | b15-19 w0.1-0.3 | add | 16 | 0.001 [-0.000, 0.004] | -0.161 [-0.228, -0.090] | 0.178 [0.094, 0.267] | 1.519 [-0.126, 3.481] |

Videos where the prompt edit moved cam_dx the intended way: prompt_neg 15 of 40, prompt_pos 26 of 40

## Same strength: what over-dialling does

Broken: DINO below 0.5 or warping error above 4x the unsteered video's. n = prompts.

| place | alpha | family | n | change in cam_dx | warp_err | DINO | CLIP | broken |
|---|---|---|---|---|---|---|---|---|
| b15-19 w0.1-0.3 | +0.5 | add | 20 | 0.210 [0.132, 0.284] | 0.013 [0.011, 0.016] | 0.835 [0.798, 0.874] | 30.922 [29.419, 32.486] | 0.000 [0.000, 0.000] |
| b15-19 w0.1-0.3 | +1 | add | 20 | 0.527 [0.401, 0.689] | 0.013 [0.011, 0.015] | 0.750 [0.704, 0.798] | 30.762 [29.217, 32.405] | 0.025 [0.000, 0.075] |
| b15-19 w0.1-0.3 | +1.5 | add | 20 | 0.417 [0.177, 0.626] | 0.013 [0.012, 0.014] | 0.612 [0.549, 0.676] | 29.617 [27.786, 31.436] | 0.250 [0.125, 0.375] |

