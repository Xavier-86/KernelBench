# 3/5 AlexNet

Implement a compact forward pass using the supplied local weights.

## Tensor layout

| Index | Name | Type | Shape |
| --- | --- | --- | --- |
| `inputs[0]` | image | float32 | [2, 3, 16, 16] |
| `inputs[1]` | conv0_weight | float32 | [8, 3, 3, 3] |
| `inputs[2]` | conv0_bias | float32 | [8] |
| `inputs[3]` | conv3_weight | float32 | [8, 8, 3, 3] |
| `inputs[4]` | conv3_bias | float32 | [8] |
| `inputs[5]` | conv6_weight | float32 | [8, 8, 3, 3] |
| `inputs[6]` | conv6_bias | float32 | [8] |
| `inputs[7]` | conv8_weight | float32 | [8, 8, 3, 3] |
| `inputs[8]` | conv8_bias | float32 | [8] |
| `inputs[9]` | conv10_weight | float32 | [8, 8, 3, 3] |
| `inputs[10]` | conv10_bias | float32 | [8] |
| `inputs[11]` | hidden_weight | float32 | [16, 32] |
| `inputs[12]` | hidden_bias | float32 | [16] |
| `inputs[13]` | classifier_weight | float32 | [10, 16] |
| `inputs[14]` | classifier_bias | float32 | [10] |
| `output` | output | float32 | [2, 10] |

## Forward pass

1. Apply `conv0` with a 3x3 kernel, stride 1, padding 1 and groups 1.
2. Apply ReLU.
3. Compute `pooled`.
4. Apply `conv3` with a 3x3 kernel, stride 1, padding 1 and groups 1.
5. Apply ReLU.
6. Compute `pooled`.
7. Apply `conv6` with a 3x3 kernel, stride 1, padding 1 and groups 1.
8. Apply ReLU.
9. Apply `conv8` with a 3x3 kernel, stride 1, padding 1 and groups 1.
10. Apply ReLU.
11. Apply `conv10` with a 3x3 kernel, stride 1, padding 1 and groups 1.
12. Apply ReLU.
13. Compute `pooled`.
14. Compute `hidden`.
15. Apply ReLU.
16. Apply the final linear classifier.

[CUDA reference](reference.cu) · [Upstream workload](https://github.com/ScalingIntelligence/KernelBench/blob/main/KernelBench/level3/5_AlexNet.py)
