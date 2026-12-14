# 3/21 EfficientNetMBConv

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
| `inputs[7]` | shrink7_weight | float32 | [4, 16] |
| `inputs[8]` | shrink7_bias | float32 | [4] |
| `inputs[9]` | expand9_weight | float32 | [16, 4] |
| `inputs[10]` | expand9_bias | float32 | [16] |
| `inputs[11]` | conv11_weight | float32 | [8, 16, 1, 1] |
| `inputs[12]` | conv11_bias | float32 | [8] |
| `output` | output | float32 | [2, 8, 16, 16] |

## Forward pass

1. Apply `conv0` with a 3x3 kernel, stride 1, padding 1 and groups 1.
2. Apply ReLU.
3. Apply `conv2` with a 1x1 kernel, stride 1, padding 1 and groups 1.
4. Apply SiLU.
5. Apply `conv4` with a 3x3 kernel, stride 1, padding 1 and groups 16.
6. Apply SiLU.
7. Compute `pooled`.
8. Compute `shrink7`.
9. Apply SiLU.
10. Compute `expand9`.
11. Scale each channel by its sigmoid gate.
12. Apply `conv11` with a 1x1 kernel, stride 1, padding 1 and groups 1.
13. Add the residual connection.

[CUDA reference](reference.cu) · [Upstream workload](https://github.com/ScalingIntelligence/KernelBench/blob/main/KernelBench/level3/21_EfficientNetMBConv.py)
