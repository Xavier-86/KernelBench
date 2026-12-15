# 3/44 MiniGPTBlock

Implement a compact forward pass using the supplied local weights.

## Tensor layout

| Index | Name | Type | Shape |
| --- | --- | --- | --- |
| `inputs[0]` | tokens | float32 | [2, 16, 16] |
| `inputs[1]` | gpt_query_weight | float32 | [16, 16] |
| `inputs[2]` | gpt_query_bias | float32 | [16] |
| `inputs[3]` | gpt_key_weight | float32 | [16, 16] |
| `inputs[4]` | gpt_key_bias | float32 | [16] |
| `inputs[5]` | gpt_value_weight | float32 | [16, 16] |
| `inputs[6]` | gpt_value_bias | float32 | [16] |
| `inputs[7]` | gpt_projection_weight | float32 | [16, 16] |
| `inputs[8]` | gpt_projection_bias | float32 | [16] |
| `inputs[9]` | gpt_up_weight | float32 | [32, 16] |
| `inputs[10]` | gpt_up_bias | float32 | [32] |
| `inputs[11]` | gpt_down_weight | float32 | [16, 32] |
| `inputs[12]` | gpt_down_bias | float32 | [16] |
| `output` | output | float32 | [2, 16, 16] |

## Forward pass

1. Apply layer normalization over the last axis with epsilon 1e-5.
2. Project queries, keys and values into two heads of width 8.
3. Compute causal attention using scaled query-key products.
4. Compute `gpt_projection`.
5. Add the residual connection.
6. Apply layer normalization over the last axis with epsilon 1e-5.
7. Compute `gpt_up`.
8. Apply GELU.
9. Compute `gpt_down`.
10. Add the residual connection.

[CUDA reference](reference.cu) · [Upstream workload](https://github.com/ScalingIntelligence/KernelBench/blob/main/KernelBench/level3/44_MiniGPTBlock.py)
