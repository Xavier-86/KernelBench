# 3/43 MinGPTCausalAttention

Implement a compact forward pass using the supplied local weights.

## Tensor layout

| Index | Name | Type | Shape |
| --- | --- | --- | --- |
| `inputs[0]` | tokens | float32 | [2, 16, 16] |
| `inputs[1]` | self_query_weight | float32 | [16, 16] |
| `inputs[2]` | self_query_bias | float32 | [16] |
| `inputs[3]` | self_key_weight | float32 | [16, 16] |
| `inputs[4]` | self_key_bias | float32 | [16] |
| `inputs[5]` | self_value_weight | float32 | [16, 16] |
| `inputs[6]` | self_value_bias | float32 | [16] |
| `inputs[7]` | self_projection_weight | float32 | [16, 16] |
| `inputs[8]` | self_projection_bias | float32 | [16] |
| `output` | output | float32 | [2, 16, 16] |

## Forward pass

1. Project queries, keys and values into two heads of width 8.
2. Compute causal attention using scaled query-key products.
3. Compute `self_projection`.

[CUDA reference](reference.cu) · [Upstream workload](https://github.com/ScalingIntelligence/KernelBench/blob/main/KernelBench/level3/43_MinGPTCausalAttention.py)
