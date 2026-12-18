# 4/9 google-bigbird-roberta-base

Map token IDs to 64 vocabulary logits per position using two attention heads of width 8. This offline variant uses synthetic embeddings and weights. Input token IDs have shape [2, 24]. Use sparse attention over local neighbors, the first token, and one deterministic long-range connection per query.

## Inputs and output

| Argument | Name | Type | Shape |
| --- | --- | --- | --- |
| `inputs[0]` | `token_ids` | int64 | `[2, 24]` |
| `inputs[1]` | `token_embedding` | float32 | `[64, 16]` |
| `inputs[2]` | `position_embedding` | float32 | `[24, 16]` |
| `inputs[3]` | `layer_query_weight` | float32 | `[16, 16]` |
| `inputs[4]` | `layer_query_bias` | float32 | `[16]` |
| `inputs[5]` | `layer_key_weight` | float32 | `[16, 16]` |
| `inputs[6]` | `layer_key_bias` | float32 | `[16]` |
| `inputs[7]` | `layer_value_weight` | float32 | `[16, 16]` |
| `inputs[8]` | `layer_value_bias` | float32 | `[16]` |
| `inputs[9]` | `layer_projection_weight` | float32 | `[16, 16]` |
| `inputs[10]` | `layer_projection_bias` | float32 | `[16]` |
| `inputs[11]` | `layer_up_weight` | float32 | `[32, 16]` |
| `inputs[12]` | `layer_up_bias` | float32 | `[32]` |
| `inputs[13]` | `layer_down_weight` | float32 | `[16, 32]` |
| `inputs[14]` | `layer_down_bias` | float32 | `[16]` |
| `inputs[15]` | `logits_weight` | float32 | `[64, 16]` |
| `inputs[16]` | `logits_bias` | float32 | `[64]` |
| `output` | `output` | float32 | `[2, 24, 64]` |

## Forward pass

For each linear layer, compute `x @ weightᵀ + bias` using the matching parameters. For each attention head, apply softmax to the allowed key scores in `Q @ Kᵀ / sqrt(8)`, multiply by `V` and concatenate the heads before projection.

1. Sum the token and position embeddings.
2. Apply layer normalization over the last axis with epsilon 1e-5.
3. Project queries, keys and values into two heads of width 8.
4. For query position `p`, allow key `j` if `abs(j - p) <= 2`, `p == 0`, `j == 0` or `j == (7*p + 3) % sequence_length`.
5. Compute `layer_projection`.
6. Add the residual connection.
7. Apply layer normalization over the last axis with epsilon 1e-5.
8. Compute `layer_up`.
9. Apply GELU.
10. Compute `layer_down`.
11. Add the residual connection.
12. Apply layer normalization over the last axis with epsilon 1e-5.
13. Project each position to the vocabulary with the logits weight and bias.

## CUDA implementation

Implement `void solve(const Tensor* inputs, Tensor output, cudaStream_t stream)` in `solution.cu`. Launch kernels on `stream` and leave all inputs unchanged. Shapes are per instance. For each instance `b`, read each tensor at offset `b * tensor.count` and write `output.count` elements at offset `b * output.count`. Process all `output.instances` instances independently.
