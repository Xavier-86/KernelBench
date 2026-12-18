# 1/10 3D tensor matrix multiplication

Contract the last axis of `A` with the first axis of `B`. Write `output[...,j] = sum_k A[...,k] * B[k,j]`.

## Inputs and output

| Argument | Name | Type | Shape |
| --- | --- | --- | --- |
| `inputs[0]` | `A` | float32 | `[16, 64, 64]` |
| `inputs[1]` | `B` | float32 | `[64, 16]` |
| `output` | `output` | float32 | `[16, 64, 16]` |

## CUDA implementation

Implement `void solve(const Tensor* inputs, Tensor output, cudaStream_t stream)` in `solution.cu`. Launch kernels on `stream` and leave all inputs unchanged. Shapes are per instance. For each instance `b`, read each tensor at offset `b * tensor.count` and write `output.count` elements at offset `b * output.count`. Process all `output.instances` instances independently.
