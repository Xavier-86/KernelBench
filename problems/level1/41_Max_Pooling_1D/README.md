# 1/41 Max Pooling 1D

Apply max pooling per sample and channel with kernel 8, stride 1, padding 4 and dilation 3. Ignore out-of-bounds positions.

## Inputs and output

| Argument | Name | Type | Shape |
| --- | --- | --- | --- |
| `inputs[0]` | `x` | float32 | `[2, 16, 64]` |
| `output` | `output` | float32 | `[2, 16, 51]` |

## CUDA implementation

Implement `void solve(const Tensor* inputs, Tensor output, cudaStream_t stream)` in `solution.cu`. Launch kernels on `stream` and leave all inputs unchanged. Shapes are per instance. For each instance `b`, read each tensor at offset `b * tensor.count` and write `output.count` elements at offset `b * output.count`. Process all `output.instances` instances independently.
