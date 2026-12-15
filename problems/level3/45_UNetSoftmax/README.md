# 3/45 UNetSoftmax

Implement a compact forward pass using the supplied local weights.

## Tensor layout

| Index | Name | Type | Shape |
| --- | --- | --- | --- |
| `inputs[0]` | image | float32 | [2, 3, 16, 16] |
| `inputs[1]` | conv0_weight | float32 | [8, 3, 3, 3] |
| `inputs[2]` | conv0_bias | float32 | [8] |
| `inputs[3]` | conv2_weight | float32 | [8, 8, 3, 3] |
| `inputs[4]` | conv2_bias | float32 | [8] |
| `inputs[5]` | conv5_weight | float32 | [16, 8, 3, 3] |
| `inputs[6]` | conv5_bias | float32 | [16] |
| `inputs[7]` | conv9_weight | float32 | [8, 24, 3, 3] |
| `inputs[8]` | conv9_bias | float32 | [8] |
| `inputs[9]` | conv11_weight | float32 | [4, 8, 1, 1] |
| `inputs[10]` | conv11_bias | float32 | [4] |
| `output` | output | float32 | [2, 4, 16, 16] |

## Forward pass

1. Apply `conv0` with a 3x3 kernel, stride 1, padding 1 and groups 1.
2. Apply ReLU.
3. Apply `conv2` with a 3x3 kernel, stride 1, padding 1 and groups 1.
4. Apply ReLU.
5. Compute `pooled`.
6. Apply `conv5` with a 3x3 kernel, stride 1, padding 1 and groups 1.
7. Apply ReLU.
8. Upsample by two with nearest-neighbor interpolation.
9. Concatenate branches on the channel axis.
10. Apply `conv9` with a 3x3 kernel, stride 1, padding 1 and groups 1.
11. Apply ReLU.
12. Apply `conv11` with a 1x1 kernel, stride 1, padding 1 and groups 1.
13. Apply softmax over the channel axis.

[CUDA reference](reference.cu) · [Upstream workload](https://github.com/ScalingIntelligence/KernelBench/blob/main/KernelBench/level3/45_UNetSoftmax.py)
