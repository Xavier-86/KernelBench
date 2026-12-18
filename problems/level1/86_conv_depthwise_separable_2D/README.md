# 1/86 Depthwise separable 2D convolution

Apply NCHW cross-correlation using `depthwise.weight` with kernel 3×3, stride 1×1, padding 1×1 and dilation 1×1. Use 8 groups. Apply NCHW cross-correlation using `pointwise.weight` with kernel 1×1, stride 1×1, padding 0×0 and dilation 1×1. Use 1 group.

## Inputs and output

| Argument | Name | Type | Shape |
| --- | --- | --- | --- |
| `inputs[0]` | `x` | float32 | `[2, 8, 24, 24]` |
| `inputs[1]` | `depthwise.weight` | float32 | `[8, 1, 3, 3]` |
| `inputs[2]` | `pointwise.weight` | float32 | `[8, 8, 1, 1]` |
| `output` | `output` | float32 | `[2, 8, 24, 24]` |

## CUDA implementation

Implement `void solve(const Tensor* inputs, Tensor output, cudaStream_t stream)` in `solution.cu`. Launch kernels on `stream` and leave all inputs unchanged. Shapes are per instance. For each instance `b`, read each tensor at offset `b * tensor.count` and write `output.count` elements at offset `b * output.count`. Process all `output.instances` instances independently.
