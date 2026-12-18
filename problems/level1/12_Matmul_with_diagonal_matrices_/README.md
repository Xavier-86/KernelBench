# 1/12 Matmul with diagonal matrices

## Formula and calculation

Scale row `i` of `B` by diagonal entry `A[i]`.

```text
output[i,j] = A[i] * B[i,j]
```

## Inputs and output

| Argument | Name | Type | Shape |
| --- | --- | --- | --- |
| `inputs[0]` | `A` | float32 | `[64]` |
| `inputs[1]` | `B` | float32 | `[64, 64]` |
| `output` | `output` | float32 | `[64, 64]` |

## CUDA implementation

Implement `void solve(const Tensor* inputs, Tensor output, cudaStream_t stream)` in `solution.cu`. Launch kernels on `stream` and leave all inputs unchanged. Shapes are per instance. For each instance `b`, read each tensor at offset `b * tensor.count` and write `output.count` elements at offset `b * output.count`. Process all `output.instances` instances independently.
