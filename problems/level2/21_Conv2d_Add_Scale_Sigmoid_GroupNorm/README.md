# 2/21 Conv2d Add Scale Sigmoid GroupNorm

Apply NCHW cross-correlation using `conv.weight` with kernel 3×3, stride 1×1, padding 0×0 and dilation 1×1. Use 1 group. Add `conv.bias` per output channel. Add `bias` and multiply by `scale` per channel. Apply sigmoid followed by group normalization with 8 groups.

Normalize each contiguous group of channels or features within a sample, including any spatial axes. Apply the supplied normalization weight and bias per channel or feature. Use `(v - mean) / sqrt(variance + 1e-5)` with population variance before any affine transform.

## Inputs and output

| Argument | Name | Type | Shape |
| --- | --- | --- | --- |
| `inputs[0]` | `x` | float32 | `[2, 8, 12, 12]` |
| `inputs[1]` | `bias` | float32 | `[32, 1, 1]` |
| `inputs[2]` | `scale` | float32 | `[32, 1, 1]` |
| `inputs[3]` | `conv.weight` | float32 | `[32, 8, 3, 3]` |
| `inputs[4]` | `conv.bias` | float32 | `[32]` |
| `inputs[5]` | `group_norm.weight` | float32 | `[32]` |
| `inputs[6]` | `group_norm.bias` | float32 | `[32]` |
| `output` | `output` | float32 | `[2, 32, 10, 10]` |

## CUDA implementation

Implement `void solve(const Tensor* inputs, Tensor output, cudaStream_t stream)` in `solution.cu`. Launch kernels on `stream` and leave all inputs unchanged. Shapes are per instance. For each instance `b`, read each tensor at offset `b * tensor.count` and write `output.count` elements at offset `b * output.count`. Process all `output.instances` instances independently.
