# 2/27 Conv3d HardSwish GroupNorm Mean

Apply NCDHW cross-correlation using `conv.weight` with kernel 4×4×4, stride 1×1×1, padding 0×0×0 and dilation 1×1×1. Use 1 group. Add `conv.bias` per output channel. Apply HardSwish and group normalization with 4 groups. Average over the spatial axes per sample and channel.

Normalize each contiguous group of channels or features within a sample, including any spatial axes. Apply the supplied normalization weight and bias per channel or feature. Use `(v - mean) / sqrt(variance + 1e-5)` with population variance before any affine transform. Use `HardSwish(v) = v * clamp((v + 3) / 6, 0, 1)`.

## Inputs and output

| Argument | Name | Type | Shape |
| --- | --- | --- | --- |
| `inputs[0]` | `x` | float32 | `[2, 3, 12, 12, 12]` |
| `inputs[1]` | `conv.weight` | float32 | `[16, 3, 4, 4, 4]` |
| `inputs[2]` | `conv.bias` | float32 | `[16]` |
| `inputs[3]` | `group_norm.weight` | float32 | `[16]` |
| `inputs[4]` | `group_norm.bias` | float32 | `[16]` |
| `output` | `output` | float32 | `[2, 16]` |

## CUDA implementation

Implement `void solve(const Tensor* inputs, Tensor output, cudaStream_t stream)` in `solution.cu`. Launch kernels on `stream` and leave all inputs unchanged. Shapes are per instance. For each instance `b`, read each tensor at offset `b * tensor.count` and write `output.count` elements at offset `b * output.count`. Process all `output.instances` instances independently.
