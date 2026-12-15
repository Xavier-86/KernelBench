# 3/25 ShuffleNetUnit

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
| `output` | output | float32 | [2, 8, 16, 16] |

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

[CUDA reference](reference.cu) · [Upstream workload](https://github.com/ScalingIntelligence/KernelBench/blob/main/KernelBench/level3/25_ShuffleNetUnit.py)
