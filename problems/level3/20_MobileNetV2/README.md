# 3/20 MobileNetV2

Implement a compact forward pass using the supplied local weights.

## Tensor layout

| Index | Name | Type | Shape |
| --- | --- | --- | --- |
| `inputs[0]` | image | float32 | [2, 3, 16, 16] |
| `inputs[1]` | conv0_weight | float32 | [8, 3, 3, 3] |
| `inputs[2]` | conv0_bias | float32 | [8] |
| `inputs[3]` | conv2_weight | float32 | [16, 8, 1, 1] |
| `inputs[4]` | conv2_bias | float32 | [16] |
| `inputs[5]` | conv4_weight | float32 | [16, 1, 3, 3] |
| `inputs[6]` | conv4_bias | float32 | [16] |
| `inputs[7]` | conv6_weight | float32 | [8, 16, 1, 1] |
| `inputs[8]` | conv6_bias | float32 | [8] |
| `inputs[9]` | conv9_weight | float32 | [16, 8, 1, 1] |
| `inputs[10]` | conv9_bias | float32 | [16] |
| `inputs[11]` | conv11_weight | float32 | [16, 1, 3, 3] |
| `inputs[12]` | conv11_bias | float32 | [16] |
| `inputs[13]` | conv13_weight | float32 | [8, 16, 1, 1] |
| `inputs[14]` | conv13_bias | float32 | [8] |
| `inputs[15]` | conv15_weight | float32 | [16, 8, 1, 1] |
| `inputs[16]` | conv15_bias | float32 | [16] |
| `inputs[17]` | conv17_weight | float32 | [16, 1, 3, 3] |
| `inputs[18]` | conv17_bias | float32 | [16] |
| `inputs[19]` | conv19_weight | float32 | [8, 16, 1, 1] |
| `inputs[20]` | conv19_bias | float32 | [8] |
| `inputs[21]` | classifier_weight | float32 | [10, 8] |
| `inputs[22]` | classifier_bias | float32 | [10] |
| `output` | output | float32 | [2, 10] |

## Forward pass

1. Apply `conv0` with a 3x3 kernel, stride 1, padding 1 and groups 1.
2. Apply ReLU.
3. Apply `conv2` with a 1x1 kernel, stride 1, padding 1 and groups 1.
4. Apply ReLU.
5. Apply `conv4` with a 3x3 kernel, stride 1, padding 1 and groups 16.
6. Apply ReLU.
7. Apply `conv6` with a 1x1 kernel, stride 1, padding 1 and groups 1.
8. Add the residual connection.
9. Compute `pooled`.
10. Apply `conv9` with a 1x1 kernel, stride 1, padding 1 and groups 1.
11. Apply ReLU.
12. Apply `conv11` with a 3x3 kernel, stride 1, padding 1 and groups 16.
13. Apply ReLU.
14. Apply `conv13` with a 1x1 kernel, stride 1, padding 1 and groups 1.
15. Add the residual connection.
16. Apply `conv15` with a 1x1 kernel, stride 1, padding 1 and groups 1.
17. Apply ReLU.
18. Apply `conv17` with a 3x3 kernel, stride 1, padding 1 and groups 16.
19. Apply ReLU.
20. Apply `conv19` with a 1x1 kernel, stride 1, padding 1 and groups 1.
21. Add the residual connection.
22. Compute `pooled`.
23. Apply the final linear classifier.

[CUDA reference](reference.cu) · [Upstream workload](https://github.com/ScalingIntelligence/KernelBench/blob/main/KernelBench/level3/20_MobileNetV2.py)
