# 1/1 Square matrix multiplication

## Formula and calculation

For each output entry, multiply matching elements along the shared dimension `k` and sum the products.

```text
output[i,j] = sum_k A[i,k] * B[k,j]
```

## Inputs and output

| Argument | Name | Type | Small | Medium | Large |
| --- | --- | --- | --- | --- | --- |
| `inputs[0]` | `A` | float32 | `[1, 1]` | `[33, 33]` | `[4096, 4096]` |
| `inputs[1]` | `B` | float32 | `[1, 1]` | `[33, 33]` | `[4096, 4096]` |
| `output` | `output` | float32 | `[1, 1]` | `[33, 33]` | `[4096, 4096]` |

## CUDA implementation

Implement `void solve(const Tensor* inputs, Tensor output, cudaStream_t stream)` in `solution.cu`. Launch kernels on `stream` and leave all inputs unchanged. Use the runtime tensor dimensions and write all `output.count` elements for every listed shape.
