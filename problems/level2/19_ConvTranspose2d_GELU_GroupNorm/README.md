# 2/19 ConvTranspose2d GELU GroupNorm

Apply NCHW transposed convolution using `conv_transpose.weight` with kernel 3×3, stride 1×1, padding 0×0 and dilation 1×1. Use 1 group. Set output padding to 0×0. Add `conv_transpose.bias` per output channel. Apply GELU and then group normalization with 8 groups.

Normalize each contiguous group of channels or features within a sample, including any spatial axes. Apply the supplied normalization weight and bias per channel or feature. Use `(v - mean) / sqrt(variance + 1e-5)` with population variance before any affine transform. Use `GELU(v) = 0.5 * v * (1 + erf(v / sqrt(2)))`.

## Inputs and output

| Argument | Name | Type | Shape |
| --- | --- | --- | --- |
| `inputs[0]` | `x` | float32 | `[2, 64, 12, 12]` |
| `inputs[1]` | `conv_transpose.weight` | float32 | `[64, 64, 3, 3]` |
| `inputs[2]` | `conv_transpose.bias` | float32 | `[64]` |
| `inputs[3]` | `group_norm.weight` | float32 | `[64]` |
| `inputs[4]` | `group_norm.bias` | float32 | `[64]` |
| `output` | `output` | float32 | `[2, 64, 14, 14]` |

## CUDA implementation

Implement `void solve(const Tensor* inputs, Tensor output, cudaStream_t stream)` in `solution.cu`. Launch kernels on `stream` and leave all inputs unchanged. Shapes are per instance. For each instance `b`, read each tensor at offset `b * tensor.count` and write `output.count` elements at offset `b * output.count`. Process all `output.instances` instances independently.
