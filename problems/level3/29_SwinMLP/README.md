# 3/29 SwinMLP

Implement a compact forward pass using the supplied local weights.

## Tensor layout

| Index | Name | Type | Shape |
| --- | --- | --- | --- |
| `inputs[0]` | image | float32 | [2, 3, 16, 16] |
| `inputs[1]` | conv0_weight | float32 | [16, 3, 4, 4] |
| `inputs[2]` | conv0_bias | float32 | [16] |
| `inputs[3]` | spatial_weight | float32 | [4, 4] |
| `inputs[4]` | spatial_bias | float32 | [4] |
| `inputs[5]` | up_weight | float32 | [32, 16] |
| `inputs[6]` | up_bias | float32 | [32] |
| `inputs[7]` | down_weight | float32 | [16, 32] |
| `inputs[8]` | down_bias | float32 | [16] |
| `inputs[9]` | classifier_weight | float32 | [10, 16] |
| `inputs[10]` | classifier_bias | float32 | [10] |
| `output` | output | float32 | [2, 10] |

## Forward pass

1. Apply `conv0` with a 4x4 kernel, stride 4, padding 1 and groups 1.
2. Flatten the spatial dimensions and transpose to token-major order.
3. Compute `window_mlp`.
4. Compute `spatial`.
5. Compute `restored`.
6. Add the residual connection.
7. Apply layer normalization over the last axis with epsilon 1e-5.
8. Compute `up`.
9. Apply GELU.
10. Compute `down`.
11. Add the residual connection.
12. Average the patch tokens.
13. Apply the final linear classifier.

[CUDA reference](reference.cu) · [Upstream workload](https://github.com/ScalingIntelligence/KernelBench/blob/main/KernelBench/level3/29_SwinMLP.py)
