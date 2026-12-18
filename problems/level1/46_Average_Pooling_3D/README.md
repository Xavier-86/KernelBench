# 1/46 Average Pooling 3D

Apply average pooling per sample and channel with kernel 3×3×3, stride 2×2×2, padding 1×1×1 and dilation 1×1×1. Count padded zeros in the average.

## Inputs and output

| Argument | Name | Type | Shape |
| --- | --- | --- | --- |
| `inputs[0]` | `x` | float32 | `[2, 8, 24, 24, 24]` |
| `output` | `output` | float32 | `[2, 8, 12, 12, 12]` |

## CUDA implementation

Implement `void solve(const Tensor* inputs, Tensor output, cudaStream_t stream)` in `solution.cu`. Launch kernels on `stream` and leave all inputs unchanged. Shapes are per instance. For each instance `b`, read each tensor at offset `b * tensor.count` and write `output.count` elements at offset `b * output.count`. Process all `output.instances` instances independently.
