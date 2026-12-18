# 1/11 4D tensor matrix multiplication

## Formula and calculation

For each output entry, multiply matching elements along the shared dimension `k` and sum the products. Keep the leading indices fixed.

```text
output[b,h,i,j] = sum_k A[b,h,i,k] * B[k,j]
```

## Inputs and output

| Argument | Name | Type | Shape |
| --- | --- | --- | --- |
| `inputs[0]` | `A` | float32 | `[2, 8, 8, 8]` |
| `inputs[1]` | `B` | float32 | `[8, 32]` |
| `output` | `output` | float32 | `[2, 8, 8, 32]` |

## CUDA implementation

Implement `void solve(const Tensor* inputs, Tensor output, cudaStream_t stream)` in `solution.cu`. Launch kernels on `stream` and leave all inputs unchanged. Shapes are per instance. For each instance `b`, read each tensor at offset `b * tensor.count` and write `output.count` elements at offset `b * output.count`. Process all `output.instances` instances independently.
