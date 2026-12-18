# 1/66 Standard 3D convolution

Apply NCDHW cross-correlation using `conv3d.weight` with kernel 3×5×7, stride 1×1×1, padding 0×0×0 and dilation 1×1×1. Use 1 group.

## Inputs and output

| Argument | Name | Type | Shape |
| --- | --- | --- | --- |
| `inputs[0]` | `x` | float32 | `[2, 3, 16, 24, 24]` |
| `inputs[1]` | `conv3d.weight` | float32 | `[8, 3, 3, 5, 7]` |
| `output` | `output` | float32 | `[2, 8, 14, 20, 18]` |

## CUDA implementation

Implement `void solve(const Tensor* inputs, Tensor output, cudaStream_t stream)` in `solution.cu`. Launch kernels on `stream` and leave all inputs unchanged. Shapes are per instance. For each instance `b`, read each tensor at offset `b * tensor.count` and write `output.count` elements at offset `b * output.count`. Process all `output.instances` instances independently.
