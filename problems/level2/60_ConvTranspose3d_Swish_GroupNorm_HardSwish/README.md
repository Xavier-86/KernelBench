# 2/60 ConvTranspose3d Swish GroupNorm HardSwish

Apply NCDHW transposed convolution using `conv_transpose.weight` with kernel 3×3×3, stride 2×2×2, padding 1×1×1 and dilation 1×1×1. Use 1 group. Set output padding to 0×0×0. Add `conv_transpose.bias` per output channel. Apply Swish, group normalization with 4 groups and HardSwish in order.

Normalize each contiguous group of channels or features within a sample, including any spatial axes. Apply the supplied normalization weight and bias per channel or feature. Use `(v - mean) / sqrt(variance + 1e-5)` with population variance before any affine transform. Use `HardSwish(v) = v * clamp((v + 3) / 6, 0, 1)`. Use `Swish(v) = v * sigmoid(v)`.

## Inputs and output

| Argument | Name | Type | Shape |
| --- | --- | --- | --- |
| `inputs[0]` | `x` | float32 | `[2, 3, 12, 12, 12]` |
| `inputs[1]` | `conv_transpose.weight` | float32 | `[3, 16, 3, 3, 3]` |
| `inputs[2]` | `conv_transpose.bias` | float32 | `[16]` |
| `inputs[3]` | `group_norm.weight` | float32 | `[16]` |
| `inputs[4]` | `group_norm.bias` | float32 | `[16]` |
| `output` | `output` | float32 | `[2, 16, 23, 23, 23]` |

## CUDA implementation

Implement `void solve(const Tensor* inputs, Tensor output, cudaStream_t stream)` in `solution.cu`. Launch kernels on `stream` and leave all inputs unchanged. Shapes are per instance. For each instance `b`, read each tensor at offset `b * tensor.count` and write `output.count` elements at offset `b * output.count`. Process all `output.instances` instances independently.
