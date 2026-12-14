# 3/11 VGG16

Implement a compact forward pass using the supplied local weights.

## Tensor layout

| Index | Name | Type | Shape |
| --- | --- | --- | --- |
| `inputs[0]` | image | float32 | [2, 3, 16, 16] |
| `inputs[1]` | conv0_weight | float32 | [8, 3, 3, 3] |
| `inputs[2]` | conv0_bias | float32 | [8] |
| `inputs[3]` | conv2_weight | float32 | [8, 8, 3, 3] |
| `inputs[4]` | conv2_bias | float32 | [8] |
| `inputs[5]` | conv5_weight | float32 | [8, 8, 3, 3] |
| `inputs[6]` | conv5_bias | float32 | [8] |
| `inputs[7]` | conv7_weight | float32 | [8, 8, 3, 3] |
| `inputs[8]` | conv7_bias | float32 | [8] |
| `inputs[9]` | conv10_weight | float32 | [8, 8, 3, 3] |
| `inputs[10]` | conv10_bias | float32 | [8] |
| `inputs[11]` | conv12_weight | float32 | [8, 8, 3, 3] |
| `inputs[12]` | conv12_bias | float32 | [8] |
| `inputs[13]` | conv14_weight | float32 | [8, 8, 3, 3] |
| `inputs[14]` | conv14_bias | float32 | [8] |
| `inputs[15]` | conv17_weight | float32 | [8, 8, 3, 3] |
| `inputs[16]` | conv17_bias | float32 | [8] |
| `inputs[17]` | conv19_weight | float32 | [8, 8, 3, 3] |
| `inputs[18]` | conv19_bias | float32 | [8] |
| `inputs[19]` | conv21_weight | float32 | [8, 8, 3, 3] |
| `inputs[20]` | conv21_bias | float32 | [8] |
| `inputs[21]` | conv24_weight | float32 | [8, 8, 3, 3] |
| `inputs[22]` | conv24_bias | float32 | [8] |
| `inputs[23]` | conv26_weight | float32 | [8, 8, 3, 3] |
| `inputs[24]` | conv26_bias | float32 | [8] |
| `inputs[25]` | conv28_weight | float32 | [8, 8, 3, 3] |
| `inputs[26]` | conv28_bias | float32 | [8] |
| `inputs[27]` | hidden_weight | float32 | [16, 8] |
| `inputs[28]` | hidden_bias | float32 | [16] |
| `inputs[29]` | classifier_weight | float32 | [10, 16] |
| `inputs[30]` | classifier_bias | float32 | [10] |
| `output` | output | float32 | [2, 10] |

## Forward pass

1. Apply `conv0` with a 3x3 kernel, stride 1, padding 1 and groups 1.
2. Apply ReLU.
3. Apply `conv2` with a 3x3 kernel, stride 1, padding 1 and groups 1.
4. Apply ReLU.
5. Compute `pooled`.
6. Apply `conv5` with a 3x3 kernel, stride 1, padding 1 and groups 1.
7. Apply ReLU.
8. Apply `conv7` with a 3x3 kernel, stride 1, padding 1 and groups 1.
9. Apply ReLU.
10. Compute `pooled`.
11. Apply `conv10` with a 3x3 kernel, stride 1, padding 1 and groups 1.
12. Apply ReLU.
13. Apply `conv12` with a 3x3 kernel, stride 1, padding 1 and groups 1.
14. Apply ReLU.
15. Apply `conv14` with a 3x3 kernel, stride 1, padding 1 and groups 1.
16. Apply ReLU.
17. Compute `pooled`.
18. Apply `conv17` with a 3x3 kernel, stride 1, padding 1 and groups 1.
19. Apply ReLU.
20. Apply `conv19` with a 3x3 kernel, stride 1, padding 1 and groups 1.
21. Apply ReLU.
22. Apply `conv21` with a 3x3 kernel, stride 1, padding 1 and groups 1.
23. Apply ReLU.
24. Compute `pooled`.
25. Apply `conv24` with a 3x3 kernel, stride 1, padding 1 and groups 1.
26. Apply ReLU.
27. Apply `conv26` with a 3x3 kernel, stride 1, padding 1 and groups 1.
28. Apply ReLU.
29. Apply `conv28` with a 3x3 kernel, stride 1, padding 1 and groups 1.
30. Apply ReLU.
31. Compute `hidden`.
32. Apply ReLU.
33. Apply the final linear classifier.

[CUDA reference](reference.cu) · [Upstream workload](https://github.com/ScalingIntelligence/KernelBench/blob/main/KernelBench/level3/11_VGG16.py)
