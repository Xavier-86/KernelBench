# 1/83 Depthwise 2D convolution

Apply NCHW cross-correlation using `conv2d.weight` with kernel 3×1, stride 1×1, padding 0×0 and dilation 1×1. Use 8 groups.

## Inputs and output

| Argument | Name | Type | Shape |
| --- | --- | --- | --- |
| `inputs[0]` | `x` | float32 | `[2, 8, 24, 24]` |
| `inputs[1]` | `conv2d.weight` | float32 | `[8, 1, 3, 1]` |
| `output` | `output` | float32 | `[2, 8, 22, 24]` |

## CUDA implementation

Implement `void solve(const Tensor* inputs, Tensor output, cudaStream_t stream)` in `solution.cu`. Launch kernels on `stream` and leave all inputs unchanged. Shapes are per instance. For each instance `b`, read each tensor at offset `b * tensor.count` and write `output.count` elements at offset `b * output.count`. Process all `output.instances` instances independently.
