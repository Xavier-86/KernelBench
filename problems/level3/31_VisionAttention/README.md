# 3/31 VisionAttention

Compute the forward pass below for each instance and write the result of the last step to `output`.

## Inputs and output

| Argument | Name | Type | Shape |
| --- | --- | --- | --- |
| `inputs[0]` | `image` | float32 | `[2, 3, 16, 16]` |
| `inputs[1]` | `conv0_weight` | float32 | `[16, 3, 4, 4]` |
| `inputs[2]` | `conv0_bias` | float32 | `[16]` |
| `inputs[3]` | `vision_query_weight` | float32 | `[16, 16]` |
| `inputs[4]` | `vision_query_bias` | float32 | `[16]` |
| `inputs[5]` | `vision_key_weight` | float32 | `[16, 16]` |
| `inputs[6]` | `vision_key_bias` | float32 | `[16]` |
| `inputs[7]` | `vision_value_weight` | float32 | `[16, 16]` |
| `inputs[8]` | `vision_value_bias` | float32 | `[16]` |
| `inputs[9]` | `vision_projection_weight` | float32 | `[16, 16]` |
| `inputs[10]` | `vision_projection_bias` | float32 | `[16]` |
| `output` | `output` | float32 | `[2, 16, 16]` |

## Forward pass

For each linear layer, compute `x @ weightᵀ + bias` using the matching parameters. For each attention head, apply softmax to the allowed key scores in `Q @ Kᵀ / sqrt(8)`, multiply by `V` and concatenate the heads before projection.

1. Apply `conv0` to `image` with a 4×4 kernel, stride 4, padding 0 and 1 group.
2. Flatten the spatial dimensions and transpose to token-major order.
3. Project queries, keys and values into two heads of width 8.
4. Compute full attention using scaled query-key products.
5. Compute `vision_projection`.
6. Add the residual connection.

## CUDA implementation

Implement `void solve(const Tensor* inputs, Tensor output, cudaStream_t stream)` in `solution.cu`. Launch kernels on `stream` and leave all inputs unchanged. Shapes are per instance. For each instance `b`, read each tensor at offset `b * tensor.count` and write `output.count` elements at offset `b * output.count`. Process all `output.instances` instances independently.
