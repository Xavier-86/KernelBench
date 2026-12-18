# 2/92 Conv2d GroupNorm Tanh HardSwish ResidualAdd LogSumExp

Apply NCHW cross-correlation using `conv.weight` with kernel 3×3, stride 1×1, padding 0×0 and dilation 1×1. Use 1 group. Add `conv.bias` per output channel. Save the convolution result. Apply group normalization with 16 groups, tanh and HardSwish. Add the saved result and compute log-sum-exp across channels at each spatial position.

Normalize each contiguous group of channels or features within a sample, including any spatial axes. Apply the supplied normalization weight and bias per channel or feature. Use `(v - mean) / sqrt(variance + 1e-5)` with population variance before any affine transform. Use `HardSwish(v) = v * clamp((v + 3) / 6, 0, 1)`.

## Inputs and output

| Argument | Name | Type | Shape |
| --- | --- | --- | --- |
| `inputs[0]` | `x` | float32 | `[2, 8, 12, 12]` |
| `inputs[1]` | `conv.weight` | float32 | `[64, 8, 3, 3]` |
| `inputs[2]` | `conv.bias` | float32 | `[64]` |
| `inputs[3]` | `group_norm.weight` | float32 | `[64]` |
| `inputs[4]` | `group_norm.bias` | float32 | `[64]` |
| `output` | `output` | float32 | `[2, 1, 10, 10]` |

## CUDA implementation

Implement `void solve(const Tensor* inputs, Tensor output, cudaStream_t stream)` in `solution.cu`. Launch kernels on `stream` and leave all inputs unchanged. Shapes are per instance. For each instance `b`, read each tensor at offset `b * tensor.count` and write `output.count` elements at offset `b * output.count`. Process all `output.instances` instances independently.
