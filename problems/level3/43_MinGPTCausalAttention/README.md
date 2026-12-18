# 3/43 MinGPTCausalAttention

Compute the forward pass below for each instance and write the result of the last step to `output`.

## Inputs and output

| Argument | Name | Type | Shape |
| --- | --- | --- | --- |
| `inputs[0]` | `tokens` | float32 | `[2, 16, 16]` |
| `inputs[1]` | `self_query_weight` | float32 | `[16, 16]` |
| `inputs[2]` | `self_query_bias` | float32 | `[16]` |
| `inputs[3]` | `self_key_weight` | float32 | `[16, 16]` |
| `inputs[4]` | `self_key_bias` | float32 | `[16]` |
| `inputs[5]` | `self_value_weight` | float32 | `[16, 16]` |
| `inputs[6]` | `self_value_bias` | float32 | `[16]` |
| `inputs[7]` | `self_projection_weight` | float32 | `[16, 16]` |
| `inputs[8]` | `self_projection_bias` | float32 | `[16]` |
| `output` | `output` | float32 | `[2, 16, 16]` |

## Forward pass

For each linear layer, compute `x @ weightᵀ + bias` using the matching parameters. For each attention head, apply softmax to the allowed key scores in `Q @ Kᵀ / sqrt(8)`, multiply by `V` and concatenate the heads before projection.

1. Project queries, keys and values into two heads of width 8.
2. Attend to all positions up to and including the current token.
3. Compute `self_projection`.

## CUDA implementation

Implement `void solve(const Tensor* inputs, Tensor output, cudaStream_t stream)` in `solution.cu`. Launch kernels on `stream` and leave all inputs unchanged. Shapes are per instance. For each instance `b`, read each tensor at offset `b * tensor.count` and write `output.count` elements at offset `b * output.count`. Process all `output.instances` instances independently.
