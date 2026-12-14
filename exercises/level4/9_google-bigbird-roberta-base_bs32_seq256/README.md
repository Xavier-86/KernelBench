# 4/9 google-bigbird-roberta-base bs32 seq256

Map token IDs to 64 vocabulary logits per position using two attention heads of width 8. This offline variant uses synthetic embeddings and weights. Input token IDs have shape [2, 24]. Use sparse attention over local neighbors, the first token, and one deterministic long-range connection per query.

## Tensor layout

| Index | Name | Type | Shape |
| --- | --- | --- | --- |
| `inputs[0]` | token_ids | int64 | [2, 24] |
| `inputs[1]` | token_embedding | float32 | [64, 16] |
| `inputs[2]` | position_embedding | float32 | [24, 16] |
| `inputs[3]` | layer_query_weight | float32 | [16, 16] |
| `inputs[4]` | layer_query_bias | float32 | [16] |
| `inputs[5]` | layer_key_weight | float32 | [16, 16] |
| `inputs[6]` | layer_key_bias | float32 | [16] |
| `inputs[7]` | layer_value_weight | float32 | [16, 16] |
| `inputs[8]` | layer_value_bias | float32 | [16] |
| `inputs[9]` | layer_projection_weight | float32 | [16, 16] |
| `inputs[10]` | layer_projection_bias | float32 | [16] |
| `inputs[11]` | layer_up_weight | float32 | [32, 16] |
| `inputs[12]` | layer_up_bias | float32 | [32] |
| `inputs[13]` | layer_down_weight | float32 | [16, 32] |
| `inputs[14]` | layer_down_bias | float32 | [16] |
| `inputs[15]` | logits_weight | float32 | [64, 16] |
| `inputs[16]` | logits_bias | float32 | [64] |
| `output` | output | float32 | [2, 24, 64] |

## Forward pass

1. Sum the token and position embeddings.
2. Apply layer normalization over the last axis with epsilon 1e-5.
3. Project queries, keys and values into two heads of width 8.
4. Compute sparse attention using scaled query-key products.
5. Compute `layer_projection`.
6. Add the residual connection.
7. Apply layer normalization over the last axis with epsilon 1e-5.
8. Compute `layer_up`.
9. Apply GELU.
10. Compute `layer_down`.
11. Add the residual connection.
12. Apply layer normalization over the last axis with epsilon 1e-5.
13. Project each position to the vocabulary with the logits weight and bias.

[CUDA reference](reference.cu) · [Upstream workload](https://github.com/ScalingIntelligence/KernelBench/blob/main/KernelBench/level4/9_google-bigbird-roberta-base_bs32_seq256.py)
