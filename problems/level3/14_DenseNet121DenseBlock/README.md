# 3/14 DenseNet121DenseBlock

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
| `output` | output | float32 | [2, 20, 16, 16] |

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

[CUDA reference](reference.cu) · [Upstream workload](https://github.com/ScalingIntelligence/KernelBench/blob/main/KernelBench/level3/14_DenseNet121DenseBlock.py)
