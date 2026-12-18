# 1/42 Max Pooling 2D

Apply max pooling per sample and channel with kernel 4×4, stride 1×1, padding 1×1 and dilation 1×1. Ignore out-of-bounds positions.

## Inputs and output

| Argument | Name | Type | Shape |
| --- | --- | --- | --- |
| `inputs[0]` | `x` | float32 | `[2, 8, 24, 24]` |
| `output` | `output` | float32 | `[2, 8, 23, 23]` |

## CUDA implementation

Implement `void solve(const Tensor* inputs, Tensor output, cudaStream_t stream)` in `solution.cu`. Launch kernels on `stream` and leave all inputs unchanged. Shapes are per instance. For each instance `b`, read each tensor at offset `b * tensor.count` and write `output.count` elements at offset `b * output.count`. Process all `output.instances` instances independently.
