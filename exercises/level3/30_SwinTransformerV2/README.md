# 3/30 SwinTransformerV2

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
| `inputs[11]` | vision_up_weight | float32 | [32, 16] |
| `inputs[12]` | vision_up_bias | float32 | [32] |
| `inputs[13]` | vision_down_weight | float32 | [16, 32] |
| `inputs[14]` | vision_down_bias | float32 | [16] |
| `inputs[15]` | shifted_query_weight | float32 | [16, 16] |
| `inputs[16]` | shifted_query_bias | float32 | [16] |
| `inputs[17]` | shifted_key_weight | float32 | [16, 16] |
| `inputs[18]` | shifted_key_bias | float32 | [16] |
| `inputs[19]` | shifted_value_weight | float32 | [16, 16] |
| `inputs[20]` | shifted_value_bias | float32 | [16] |
| `inputs[21]` | shifted_projection_weight | float32 | [16, 16] |
| `inputs[22]` | shifted_projection_bias | float32 | [16] |
| `inputs[23]` | shifted_up_weight | float32 | [32, 16] |
| `inputs[24]` | shifted_up_bias | float32 | [32] |
| `inputs[25]` | shifted_down_weight | float32 | [16, 32] |
| `inputs[26]` | shifted_down_bias | float32 | [16] |
| `inputs[27]` | classifier_weight | float32 | [10, 16] |
| `inputs[28]` | classifier_bias | float32 | [10] |
| `output` | output | float32 | [2, 10] |

## Forward pass

1. Apply `conv0` with a 4x4 kernel, stride 4, padding 1 and groups 1.
2. Flatten the spatial dimensions and transpose to token-major order.
3. Apply layer normalization over the last axis with epsilon 1e-5.
4. Project queries, keys and values into two heads of width 8.
5. Compute window attention using scaled query-key products.
6. Compute `vision_projection`.
7. Add the residual connection.
8. Apply layer normalization over the last axis with epsilon 1e-5.
9. Compute `vision_up`.
10. Apply GELU.
11. Compute `vision_down`.
12. Add the residual connection.
13. Shift patch tokens left by two positions.
14. Apply layer normalization over the last axis with epsilon 1e-5.
15. Project queries, keys and values into two heads of width 8.
16. Compute window attention using scaled query-key products.
17. Compute `shifted_projection`.
18. Add the residual connection.
19. Apply layer normalization over the last axis with epsilon 1e-5.
20. Compute `shifted_up`.
21. Apply GELU.
22. Compute `shifted_down`.
23. Add the residual connection.
24. Average the patch tokens.
25. Apply the final linear classifier.

[CUDA reference](reference.cu) · [Upstream workload](https://github.com/ScalingIntelligence/KernelBench/blob/main/KernelBench/level3/30_SwinTransformerV2.py)
