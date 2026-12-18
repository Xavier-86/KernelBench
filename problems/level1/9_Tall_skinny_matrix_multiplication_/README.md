# 1/9 Tall skinny matrix multiplication

## Formula and calculation

For each output entry, multiply matching elements along the shared dimension `k` and sum the products.

```text
output[i,j] = sum_k A[i,k] * B[k,j]
```

## Inputs and output

| Argument | Name | Type | Shape |
| --- | --- | --- | --- |
| `inputs[0]` | `A` | float32 | `[64, 32]` |
| `inputs[1]` | `B` | float32 | `[32, 64]` |
| `output` | `output` | float32 | `[64, 64]` |

## CUDA implementation

Implement `void solve(const Tensor* inputs, Tensor output, cudaStream_t stream)` in `solution.cu`. Launch kernels on `stream` and leave all inputs unchanged. Shapes are per instance. For each instance `b`, read each tensor at offset `b * tensor.count` and write `output.count` elements at offset `b * output.count`. Process all `output.instances` instances independently.
