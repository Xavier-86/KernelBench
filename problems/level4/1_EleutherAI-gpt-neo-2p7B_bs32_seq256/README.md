# 4/1 EleutherAI-gpt-neo-2p7B

Map token IDs to 64 vocabulary logits per position using two attention heads of width 8. This offline variant uses synthetic embeddings and weights. Input token IDs have shape [2, 24]. Apply a global causal block followed by an eight-token local causal block.

## Inputs and output

| Argument | Name | Type | Shape |
| --- | --- | --- | --- |
| `inputs[0]` | `token_ids` | int64 | `[2, 24]` |
| `inputs[1]` | `token_embedding` | float32 | `[64, 16]` |
| `inputs[2]` | `position_embedding` | float32 | `[24, 16]` |
| `inputs[3]` | `global_layer_query_weight` | float32 | `[16, 16]` |
| `inputs[4]` | `global_layer_query_bias` | float32 | `[16]` |
| `inputs[5]` | `global_layer_key_weight` | float32 | `[16, 16]` |
| `inputs[6]` | `global_layer_key_bias` | float32 | `[16]` |
| `inputs[7]` | `global_layer_value_weight` | float32 | `[16, 16]` |
| `inputs[8]` | `global_layer_value_bias` | float32 | `[16]` |
| `inputs[9]` | `global_layer_projection_weight` | float32 | `[16, 16]` |
| `inputs[10]` | `global_layer_projection_bias` | float32 | `[16]` |
| `inputs[11]` | `global_layer_up_weight` | float32 | `[32, 16]` |
| `inputs[12]` | `global_layer_up_bias` | float32 | `[32]` |
| `inputs[13]` | `global_layer_down_weight` | float32 | `[16, 32]` |
| `inputs[14]` | `global_layer_down_bias` | float32 | `[16]` |
| `inputs[15]` | `layer_query_weight` | float32 | `[16, 16]` |
| `inputs[16]` | `layer_query_bias` | float32 | `[16]` |
| `inputs[17]` | `layer_key_weight` | float32 | `[16, 16]` |
| `inputs[18]` | `layer_key_bias` | float32 | `[16]` |
| `inputs[19]` | `layer_value_weight` | float32 | `[16, 16]` |
| `inputs[20]` | `layer_value_bias` | float32 | `[16]` |
| `inputs[21]` | `layer_projection_weight` | float32 | `[16, 16]` |
| `inputs[22]` | `layer_projection_bias` | float32 | `[16]` |
| `inputs[23]` | `layer_up_weight` | float32 | `[32, 16]` |
| `inputs[24]` | `layer_up_bias` | float32 | `[32]` |
| `inputs[25]` | `layer_down_weight` | float32 | `[16, 32]` |
| `inputs[26]` | `layer_down_bias` | float32 | `[16]` |
| `inputs[27]` | `logits_weight` | float32 | `[64, 16]` |
| `inputs[28]` | `logits_bias` | float32 | `[64]` |
| `output` | `output` | float32 | `[2, 24, 64]` |

## Forward pass

For each linear layer, compute `x @ weightᵀ + bias` using the matching parameters. For each attention head, apply softmax to the allowed key scores in `Q @ Kᵀ / sqrt(8)`, multiply by `V` and concatenate the heads before projection.

1. Sum the token and position embeddings.
2. Apply layer normalization over the last axis with epsilon 1e-5.
3. Project queries, keys and values into two heads of width 8.
4. Attend to all positions up to and including the current token.
5. Compute `global_layer_projection`.
6. Add the residual connection.
7. Apply layer normalization over the last axis with epsilon 1e-5.
8. Compute `global_layer_up`.
9. Apply GELU.
10. Compute `global_layer_down`.
11. Add the residual connection.
12. Apply layer normalization over the last axis with epsilon 1e-5.
13. Project queries, keys and values into two heads of width 8.
14. Attend to the current token and up to seven preceding tokens.
15. Compute `layer_projection`.
16. Add the residual connection.
17. Apply layer normalization over the last axis with epsilon 1e-5.
18. Compute `layer_up`.
19. Apply GELU.
20. Compute `layer_down`.
21. Add the residual connection.
22. Apply layer normalization over the last axis with epsilon 1e-5.
23. Project each position to the vocabulary with the logits weight and bias.

## CUDA implementation

Implement `void solve(const Tensor* inputs, Tensor output, cudaStream_t stream)` in `solution.cu`. Launch kernels on `stream` and leave all inputs unchanged. Shapes are per instance. For each instance `b`, read each tensor at offset `b * tensor.count` and write `output.count` elements at offset `b * output.count`. Process all `output.instances` instances independently.
