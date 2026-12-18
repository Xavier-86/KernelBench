# 3/44 MiniGPTBlock

Compute the forward pass below for each instance and write the result of the last step to `output`.

## Inputs and output

| Argument | Name | Type | Shape |
| --- | --- | --- | --- |
| `inputs[0]` | `tokens` | float32 | `[2, 16, 16]` |
| `inputs[1]` | `gpt_query_weight` | float32 | `[16, 16]` |
| `inputs[2]` | `gpt_query_bias` | float32 | `[16]` |
| `inputs[3]` | `gpt_key_weight` | float32 | `[16, 16]` |
| `inputs[4]` | `gpt_key_bias` | float32 | `[16]` |
| `inputs[5]` | `gpt_value_weight` | float32 | `[16, 16]` |
| `inputs[6]` | `gpt_value_bias` | float32 | `[16]` |
| `inputs[7]` | `gpt_projection_weight` | float32 | `[16, 16]` |
| `inputs[8]` | `gpt_projection_bias` | float32 | `[16]` |
| `inputs[9]` | `gpt_up_weight` | float32 | `[32, 16]` |
| `inputs[10]` | `gpt_up_bias` | float32 | `[32]` |
| `inputs[11]` | `gpt_down_weight` | float32 | `[16, 32]` |
| `inputs[12]` | `gpt_down_bias` | float32 | `[16]` |
| `output` | `output` | float32 | `[2, 16, 16]` |

## Forward pass

For each linear layer, compute `x @ weightᵀ + bias` using the matching parameters. For each attention head, apply softmax to the allowed key scores in `Q @ Kᵀ / sqrt(8)`, multiply by `V` and concatenate the heads before projection.

1. Apply layer normalization over the last axis with epsilon 1e-5.
2. Project queries, keys and values into two heads of width 8.
3. Attend to all positions up to and including the current token.
4. Compute `gpt_projection`.
5. Add the residual connection.
6. Apply layer normalization over the last axis with epsilon 1e-5.
7. Compute `gpt_up`.
8. Apply GELU.
9. Compute `gpt_down`.
10. Add the residual connection.

## CUDA implementation

Implement `void solve(const Tensor* inputs, Tensor output, cudaStream_t stream)` in `solution.cu`. Launch kernels on `stream` and leave all inputs unchanged. Shapes are per instance. For each instance `b`, read each tensor at offset `b * tensor.count` and write `output.count` elements at offset `b * output.count`. Process all `output.instances` instances independently.
