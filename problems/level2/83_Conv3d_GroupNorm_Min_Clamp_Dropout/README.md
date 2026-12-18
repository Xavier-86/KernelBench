# 2/83 Conv3d GroupNorm Min Clamp Dropout

Apply NCDHW cross-correlation using `conv.weight` with kernel 3×3×3, stride 1×1×1, padding 0×0×0 and dilation 1×1×1. Use 1 group. Add `conv.bias` per output channel. Apply group normalization with 8 groups, take the elementwise minimum with zero and clamp to `[0, 1]`. Dropout is disabled, so all finite results are zero.

Normalize each contiguous group of channels or features within a sample, including any spatial axes. Apply the supplied normalization weight and bias per channel or feature. Use `(v - mean) / sqrt(variance + 1e-5)` with population variance before any affine transform.

## Inputs and output

| Argument | Name | Type | Shape |
| --- | --- | --- | --- |
| `inputs[0]` | `x` | float32 | `[2, 3, 12, 12, 12]` |
| `inputs[1]` | `conv.weight` | float32 | `[16, 3, 3, 3, 3]` |
| `inputs[2]` | `conv.bias` | float32 | `[16]` |
| `inputs[3]` | `norm.weight` | float32 | `[16]` |
| `inputs[4]` | `norm.bias` | float32 | `[16]` |
| `output` | `output` | float32 | `[2, 16, 10, 10, 10]` |

## CUDA implementation

Implement `void solve(const Tensor* inputs, Tensor output, cudaStream_t stream)` in `solution.cu`. Launch kernels on `stream` and leave all inputs unchanged. Shapes are per instance. For each instance `b`, read each tensor at offset `b * tensor.count` and write `output.count` elements at offset `b * output.count`. Process all `output.instances` instances independently.
