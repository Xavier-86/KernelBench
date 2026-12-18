# 2/34 ConvTranspose3d LayerNorm GELU Scaling

Apply NCDHW transposed convolution using `conv_transpose.weight` with kernel 4×4×4, stride 2×2×2, padding 1×1×1 and dilation 1×1×1. Use 1 group. Set output padding to 0×0×0. Add `conv_transpose.bias` per output channel. Apply layer normalization along the last axis with `layer_norm.weight` and `layer_norm.bias`. Apply GELU with a final scale of 1.

Use `(v - mean) / sqrt(variance + 1e-5)` with population variance before any affine transform. Use `GELU(v) = 0.5 * v * (1 + erf(v / sqrt(2)))`.

## Inputs and output

| Argument | Name | Type | Shape |
| --- | --- | --- | --- |
| `inputs[0]` | `x` | float32 | `[2, 32, 12, 12, 32]` |
| `inputs[1]` | `conv_transpose.weight` | float32 | `[32, 64, 4, 4, 4]` |
| `inputs[2]` | `conv_transpose.bias` | float32 | `[64]` |
| `inputs[3]` | `layer_norm.weight` | float32 | `[64]` |
| `inputs[4]` | `layer_norm.bias` | float32 | `[64]` |
| `output` | `output` | float32 | `[2, 64, 24, 24, 64]` |

## CUDA implementation

Implement `void solve(const Tensor* inputs, Tensor output, cudaStream_t stream)` in `solution.cu`. Launch kernels on `stream` and leave all inputs unchanged. Shapes are per instance. For each instance `b`, read each tensor at offset `b * tensor.count` and write `output.count` elements at offset `b * output.count`. Process all `output.instances` instances independently.
