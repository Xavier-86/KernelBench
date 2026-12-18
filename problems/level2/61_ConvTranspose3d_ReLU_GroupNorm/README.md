# 2/61 ConvTranspose3d ReLU GroupNorm

Apply NCDHW transposed convolution using `conv_transpose.weight` with kernel 3×3×3, stride 1×1×1, padding 0×0×0 and dilation 1×1×1. Use 1 group. Set output padding to 0×0×0. Apply ReLU followed by group normalization with 8 groups.

Normalize each contiguous group of channels or features within a sample, including any spatial axes. Apply the supplied normalization weight and bias per channel or feature. Use `(v - mean) / sqrt(variance + 1e-5)` with population variance before any affine transform.

## Inputs and output

| Argument | Name | Type | Shape |
| --- | --- | --- | --- |
| `inputs[0]` | `x` | float32 | `[2, 64, 12, 12, 12]` |
| `inputs[1]` | `conv_transpose.weight` | float32 | `[64, 128, 3, 3, 3]` |
| `inputs[2]` | `group_norm.weight` | float32 | `[128]` |
| `inputs[3]` | `group_norm.bias` | float32 | `[128]` |
| `output` | `output` | float32 | `[2, 128, 14, 14, 14]` |

## CUDA implementation

Implement `void solve(const Tensor* inputs, Tensor output, cudaStream_t stream)` in `solution.cu`. Launch kernels on `stream` and leave all inputs unchanged. Shapes are per instance. For each instance `b`, read each tensor at offset `b * tensor.count` and write `output.count` elements at offset `b * output.count`. Process all `output.instances` instances independently.
