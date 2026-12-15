# 3/31 VisionAttention

Implement a compact forward pass using the supplied local weights.

## Tensor layout

| Index | Name | Type | Shape |
| --- | --- | --- | --- |
| `inputs[0]` | image | float32 | [2, 3, 16, 16] |
| `inputs[1]` | conv0_weight | float32 | [16, 3, 4, 4] |
| `inputs[2]` | conv0_bias | float32 | [16] |
| `inputs[3]` | vision_query_weight | float32 | [16, 16] |
| `inputs[4]` | vision_query_bias | float32 | [16] |
| `inputs[5]` | vision_key_weight | float32 | [16, 16] |
| `inputs[6]` | vision_key_bias | float32 | [16] |
| `inputs[7]` | vision_value_weight | float32 | [16, 16] |
| `inputs[8]` | vision_value_bias | float32 | [16] |
| `inputs[9]` | vision_projection_weight | float32 | [16, 16] |
| `inputs[10]` | vision_projection_bias | float32 | [16] |
| `output` | output | float32 | [2, 16, 16] |

## Forward pass

1. Apply `conv0` with a 4x4 kernel, stride 4, padding 1 and groups 1.
2. Flatten the spatial dimensions and transpose to token-major order.
3. Project queries, keys and values into two heads of width 8.
4. Compute full attention using scaled query-key products.
5. Compute `vision_projection`.
6. Add the residual connection.

[CUDA reference](reference.cu) · [Upstream workload](https://github.com/ScalingIntelligence/KernelBench/blob/main/KernelBench/level3/31_VisionAttention.py)
