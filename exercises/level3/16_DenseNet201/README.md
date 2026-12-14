# 3/16 DenseNet201

Implement a compact forward pass using the supplied local weights.

## Tensor layout

| Index | Name | Type | Shape |
| --- | --- | --- | --- |
| `inputs[0]` | image | float32 | [2, 3, 16, 16] |
| `inputs[1]` | conv0_weight | float32 | [8, 3, 3, 3] |
| `inputs[2]` | conv0_bias | float32 | [8] |
| `inputs[3]` | conv3_weight | float32 | [4, 8, 3, 3] |
| `inputs[4]` | conv3_bias | float32 | [4] |
| `inputs[5]` | conv6_weight | float32 | [4, 12, 3, 3] |
| `inputs[6]` | conv6_bias | float32 | [4] |
| `inputs[7]` | conv9_weight | float32 | [4, 16, 3, 3] |
| `inputs[8]` | conv9_bias | float32 | [4] |
| `inputs[9]` | conv11_weight | float32 | [8, 20, 1, 1] |
| `inputs[10]` | conv11_bias | float32 | [8] |
| `inputs[11]` | conv15_weight | float32 | [4, 8, 3, 3] |
| `inputs[12]` | conv15_bias | float32 | [4] |
| `inputs[13]` | conv18_weight | float32 | [4, 12, 3, 3] |
| `inputs[14]` | conv18_bias | float32 | [4] |
| `inputs[15]` | conv21_weight | float32 | [4, 16, 3, 3] |
| `inputs[16]` | conv21_bias | float32 | [4] |
| `inputs[17]` | conv24_weight | float32 | [4, 20, 3, 3] |
| `inputs[18]` | conv24_bias | float32 | [4] |
| `inputs[19]` | conv27_weight | float32 | [4, 24, 3, 3] |
| `inputs[20]` | conv27_bias | float32 | [4] |
| `inputs[21]` | classifier_weight | float32 | [10, 28] |
| `inputs[22]` | classifier_bias | float32 | [10] |
| `output` | output | float32 | [2, 10] |

## Forward pass

1. Apply `conv0` with a 3x3 kernel, stride 1, padding 1 and groups 1.
2. Apply ReLU.
3. Apply ReLU.
4. Apply `conv3` with a 3x3 kernel, stride 1, padding 1 and groups 1.
5. Concatenate branches on the channel axis.
6. Apply ReLU.
7. Apply `conv6` with a 3x3 kernel, stride 1, padding 1 and groups 1.
8. Concatenate branches on the channel axis.
9. Apply ReLU.
10. Apply `conv9` with a 3x3 kernel, stride 1, padding 1 and groups 1.
11. Concatenate branches on the channel axis.
12. Apply `conv11` with a 1x1 kernel, stride 1, padding 1 and groups 1.
13. Apply ReLU.
14. Compute `pooled`.
15. Apply ReLU.
16. Apply `conv15` with a 3x3 kernel, stride 1, padding 1 and groups 1.
17. Concatenate branches on the channel axis.
18. Apply ReLU.
19. Apply `conv18` with a 3x3 kernel, stride 1, padding 1 and groups 1.
20. Concatenate branches on the channel axis.
21. Apply ReLU.
22. Apply `conv21` with a 3x3 kernel, stride 1, padding 1 and groups 1.
23. Concatenate branches on the channel axis.
24. Apply ReLU.
25. Apply `conv24` with a 3x3 kernel, stride 1, padding 1 and groups 1.
26. Concatenate branches on the channel axis.
27. Apply ReLU.
28. Apply `conv27` with a 3x3 kernel, stride 1, padding 1 and groups 1.
29. Concatenate branches on the channel axis.
30. Compute `pooled`.
31. Apply the final linear classifier.

[CUDA reference](reference.cu) · [Upstream workload](https://github.com/ScalingIntelligence/KernelBench/blob/main/KernelBench/level3/16_DenseNet201.py)
