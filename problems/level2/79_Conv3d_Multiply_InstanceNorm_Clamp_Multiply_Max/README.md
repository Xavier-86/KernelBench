# 2/79 Conv3d Multiply InstanceNorm Clamp Multiply Max

Apply NCDHW cross-correlation using `conv.weight` with kernel 3×3×3, stride 1×1×1, padding 0×0×0 and dilation 1×1×1. Use 1 group. Add `conv.bias` per output channel. Multiply by `multiplier` per channel. Apply instance normalization over all spatial axes without an affine transform. Clamp to `[-1, 1]`, multiply by the same per-channel values and take the maximum across channels.

Use `(v - mean) / sqrt(variance + 1e-5)` with population variance before any affine transform.

## Inputs and output

| Argument | Name | Type | Shape |
| --- | --- | --- | --- |
| `inputs[0]` | `x` | float32 | `[2, 3, 12, 12, 12]` |
| `inputs[1]` | `multiplier` | float32 | `[16, 1, 1, 1]` |
| `inputs[2]` | `conv.weight` | float32 | `[16, 3, 3, 3, 3]` |
| `inputs[3]` | `conv.bias` | float32 | `[16]` |
| `output` | `output` | float32 | `[2, 10, 10, 10]` |

## CUDA implementation

Implement `void solve(const Tensor* inputs, Tensor output, cudaStream_t stream)` in `solution.cu`. Launch kernels on `stream` and leave all inputs unchanged. Shapes are per instance. For each instance `b`, read each tensor at offset `b * tensor.count` and write `output.count` elements at offset `b * output.count`. Process all `output.instances` instances independently.
