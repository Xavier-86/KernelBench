# 1/3 Batched matrix multiplication

## Formula and calculation

For each output entry, multiply matching elements along the shared dimension `k` and sum the products. Keep the leading indices fixed.

```text
output[b,i,j] = sum_k A[b,i,k] * B[b,k,j]
```

## Inputs and output

| Argument | Name | Type | Shape |
| --- | --- | --- | --- |
| `inputs[0]` | `A` | float32 | `[2, 32, 32]` |
| `inputs[1]` | `B` | float32 | `[2, 32, 48]` |
| `output` | `output` | float32 | `[2, 32, 48]` |

## CUDA implementation

Implement `void solve(const Tensor* inputs, Tensor output, cudaStream_t stream)` in `solution.cu`. Launch kernels on `stream` and leave all inputs unchanged. Shapes are per instance. For each instance `b`, read each tensor at offset `b * tensor.count` and write `output.count` elements at offset `b * output.count`. Process all `output.instances` instances independently.
