# 3/7 GoogleNetInceptionV1

Implement a compact forward pass using the supplied local weights.

## Tensor layout

| Index | Name | Type | Shape |
| --- | --- | --- | --- |
| `inputs[0]` | image | float32 | [2, 3, 16, 16] |
| `inputs[1]` | conv0_weight | float32 | [8, 3, 3, 3] |
| `inputs[2]` | conv0_bias | float32 | [8] |
| `inputs[3]` | conv2_weight | float32 | [4, 8, 1, 1] |
| `inputs[4]` | conv2_bias | float32 | [4] |
| `inputs[5]` | conv4_weight | float32 | [4, 8, 1, 1] |
| `inputs[6]` | conv4_bias | float32 | [4] |
| `inputs[7]` | conv6_weight | float32 | [4, 4, 3, 3] |
| `inputs[8]` | conv6_bias | float32 | [4] |
| `inputs[9]` | conv8_weight | float32 | [4, 8, 1, 1] |
| `inputs[10]` | conv8_bias | float32 | [4] |
| `inputs[11]` | conv10_weight | float32 | [4, 4, 5, 5] |
| `inputs[12]` | conv10_bias | float32 | [4] |
| `inputs[13]` | conv14_weight | float32 | [4, 8, 1, 1] |
| `inputs[14]` | conv14_bias | float32 | [4] |
| `inputs[15]` | conv19_weight | float32 | [4, 16, 1, 1] |
| `inputs[16]` | conv19_bias | float32 | [4] |
| `inputs[17]` | conv21_weight | float32 | [4, 16, 1, 1] |
| `inputs[18]` | conv21_bias | float32 | [4] |
| `inputs[19]` | conv23_weight | float32 | [4, 4, 3, 3] |
| `inputs[20]` | conv23_bias | float32 | [4] |
| `inputs[21]` | conv25_weight | float32 | [4, 16, 1, 1] |
| `inputs[22]` | conv25_bias | float32 | [4] |
| `inputs[23]` | conv27_weight | float32 | [4, 4, 5, 5] |
| `inputs[24]` | conv27_bias | float32 | [4] |
| `inputs[25]` | conv31_weight | float32 | [4, 16, 1, 1] |
| `inputs[26]` | conv31_bias | float32 | [4] |
| `inputs[27]` | classifier_weight | float32 | [10, 16] |
| `inputs[28]` | classifier_bias | float32 | [10] |
| `output` | output | float32 | [2, 10] |

## Forward pass

1. Apply `conv0` with a 3x3 kernel, stride 1, padding 1 and groups 1.
2. Apply ReLU.
3. Apply `conv2` with a 1x1 kernel, stride 1, padding 1 and groups 1.
4. Apply ReLU.
5. Apply `conv4` with a 1x1 kernel, stride 1, padding 1 and groups 1.
6. Apply ReLU.
7. Apply `conv6` with a 3x3 kernel, stride 1, padding 1 and groups 1.
8. Apply ReLU.
9. Apply `conv8` with a 1x1 kernel, stride 1, padding 1 and groups 1.
10. Apply ReLU.
11. Apply `conv10` with a 5x5 kernel, stride 1, padding 1 and groups 1.
12. Apply ReLU.
13. Compute `pool_branch`.
14. Concatenate branches on the channel axis.
15. Apply `conv14` with a 1x1 kernel, stride 1, padding 1 and groups 1.
16. Apply ReLU.
17. Concatenate branches on the channel axis.
18. Concatenate branches on the channel axis.
19. Compute `pooled`.
20. Apply `conv19` with a 1x1 kernel, stride 1, padding 1 and groups 1.
21. Apply ReLU.
22. Apply `conv21` with a 1x1 kernel, stride 1, padding 1 and groups 1.
23. Apply ReLU.
24. Apply `conv23` with a 3x3 kernel, stride 1, padding 1 and groups 1.
25. Apply ReLU.
26. Apply `conv25` with a 1x1 kernel, stride 1, padding 1 and groups 1.
27. Apply ReLU.
28. Apply `conv27` with a 5x5 kernel, stride 1, padding 1 and groups 1.
29. Apply ReLU.
30. Compute `pool_branch`.
31. Concatenate branches on the channel axis.
32. Apply `conv31` with a 1x1 kernel, stride 1, padding 1 and groups 1.
33. Apply ReLU.
34. Concatenate branches on the channel axis.
35. Concatenate branches on the channel axis.
36. Compute `pooled`.
37. Apply the final linear classifier.

[CUDA reference](reference.cu) · [Upstream workload](https://github.com/ScalingIntelligence/KernelBench/blob/main/KernelBench/level3/7_GoogleNetInceptionV1.py)
