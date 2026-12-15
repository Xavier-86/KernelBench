# 3/26 ShuffleNet

Implement a compact forward pass using the supplied local weights.

## Tensor layout

| Index | Name | Type | Shape |
| --- | --- | --- | --- |
| `inputs[0]` | image | float32 | [2, 3, 16, 16] |
| `inputs[1]` | conv0_weight | float32 | [8, 3, 3, 3] |
| `inputs[2]` | conv0_bias | float32 | [8] |
| `inputs[3]` | conv2_weight | float32 | [8, 4, 1, 1] |
| `inputs[4]` | conv2_bias | float32 | [8] |
| `inputs[5]` | conv5_weight | float32 | [8, 1, 3, 3] |
| `inputs[6]` | conv5_bias | float32 | [8] |
| `inputs[7]` | conv7_weight | float32 | [8, 4, 1, 1] |
| `inputs[8]` | conv7_bias | float32 | [8] |
| `inputs[9]` | conv11_weight | float32 | [8, 4, 1, 1] |
| `inputs[10]` | conv11_bias | float32 | [8] |
| `inputs[11]` | conv14_weight | float32 | [8, 1, 3, 3] |
| `inputs[12]` | conv14_bias | float32 | [8] |
| `inputs[13]` | conv16_weight | float32 | [8, 4, 1, 1] |
| `inputs[14]` | conv16_bias | float32 | [8] |
| `inputs[15]` | classifier_weight | float32 | [10, 8] |
| `inputs[16]` | classifier_bias | float32 | [10] |
| `output` | output | float32 | [2, 10] |

## Forward pass

1. Apply `conv0` with a 3x3 kernel, stride 1, padding 1 and groups 1.
2. Apply ReLU.
3. Apply `conv2` with a 1x1 kernel, stride 1, padding 1 and groups 2.
4. Apply ReLU.
5. Interleave the two channel groups.
6. Apply `conv5` with a 3x3 kernel, stride 1, padding 1 and groups 8.
7. Apply ReLU.
8. Apply `conv7` with a 1x1 kernel, stride 1, padding 1 and groups 2.
9. Add the residual connection.
10. Apply ReLU.
11. Compute `pooled`.
12. Apply `conv11` with a 1x1 kernel, stride 1, padding 1 and groups 2.
13. Apply ReLU.
14. Interleave the two channel groups.
15. Apply `conv14` with a 3x3 kernel, stride 1, padding 1 and groups 8.
16. Apply ReLU.
17. Apply `conv16` with a 1x1 kernel, stride 1, padding 1 and groups 2.
18. Add the residual connection.
19. Apply ReLU.
20. Compute `pooled`.
21. Apply the final linear classifier.

[CUDA reference](reference.cu) · [Upstream workload](https://github.com/ScalingIntelligence/KernelBench/blob/main/KernelBench/level3/26_ShuffleNet.py)
