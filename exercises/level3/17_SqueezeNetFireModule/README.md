# 3/17 SqueezeNetFireModule

Implement a compact forward pass using the supplied local weights.

## Tensor layout

| Index | Name | Type | Shape |
| --- | --- | --- | --- |
| `inputs[0]` | image | float32 | [2, 3, 16, 16] |
| `inputs[1]` | conv0_weight | float32 | [8, 3, 3, 3] |
| `inputs[2]` | conv0_bias | float32 | [8] |
| `inputs[3]` | conv2_weight | float32 | [4, 8, 1, 1] |
| `inputs[4]` | conv2_bias | float32 | [4] |
| `inputs[5]` | conv4_weight | float32 | [8, 4, 1, 1] |
| `inputs[6]` | conv4_bias | float32 | [8] |
| `inputs[7]` | conv6_weight | float32 | [8, 4, 3, 3] |
| `inputs[8]` | conv6_bias | float32 | [8] |
| `output` | output | float32 | [2, 16, 16, 16] |

## Forward pass

1. Apply `conv0` with a 3x3 kernel, stride 1, padding 1 and groups 1.
2. Apply ReLU.
3. Apply `conv2` with a 1x1 kernel, stride 1, padding 1 and groups 1.
4. Apply ReLU.
5. Apply `conv4` with a 1x1 kernel, stride 1, padding 1 and groups 1.
6. Apply ReLU.
7. Apply `conv6` with a 3x3 kernel, stride 1, padding 1 and groups 1.
8. Apply ReLU.
9. Concatenate branches on the channel axis.

[CUDA reference](reference.cu) · [Upstream workload](https://github.com/ScalingIntelligence/KernelBench/blob/main/KernelBench/level3/17_SqueezeNetFireModule.py)
