# 3/29 SwinMLP

Compute the forward pass below for each instance and write the result of the last step to `output`.

## Inputs and output

| Argument | Name | Type | Shape |
| --- | --- | --- | --- |
| `inputs[0]` | `image` | float32 | `[2, 3, 16, 16]` |
| `inputs[1]` | `conv0_weight` | float32 | `[16, 3, 4, 4]` |
| `inputs[2]` | `conv0_bias` | float32 | `[16]` |
| `inputs[3]` | `spatial_weight` | float32 | `[4, 4]` |
| `inputs[4]` | `spatial_bias` | float32 | `[4]` |
| `inputs[5]` | `up_weight` | float32 | `[32, 16]` |
| `inputs[6]` | `up_bias` | float32 | `[32]` |
| `inputs[7]` | `down_weight` | float32 | `[16, 32]` |
| `inputs[8]` | `down_bias` | float32 | `[16]` |
| `inputs[9]` | `classifier_weight` | float32 | `[10, 16]` |
| `inputs[10]` | `classifier_bias` | float32 | `[10]` |
| `output` | `output` | float32 | `[2, 10]` |

## Forward pass

For each linear layer, compute `x @ weightᵀ + bias` using the matching parameters.

1. Apply `conv0` to `image` with a 4×4 kernel, stride 4, padding 0 and 1 group.
2. Flatten the spatial dimensions and transpose to token-major order.
3. Group consecutive tokens in fours and transpose each 4×16 block to 16×4.
4. Apply the `spatial` linear layer to each row of four values.
5. Transpose each block back to 4×16.
6. Add the outputs of steps 2 and 5.
7. Apply layer normalization over the last axis with epsilon 1e-5.
8. Compute `up`.
9. Apply GELU.
10. Compute `down`.
11. Add the outputs of steps 6 and 10.
12. Average the patch tokens.
13. Apply the final linear classifier.

## CUDA implementation

Implement `void solve(const Tensor* inputs, Tensor output, cudaStream_t stream)` in `solution.cu`. Launch kernels on `stream` and leave all inputs unchanged. Shapes are per instance. For each instance `b`, read each tensor at offset `b * tensor.count` and write `output.count` elements at offset `b * output.count`. Process all `output.instances` instances independently.
