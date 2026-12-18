# 1/2 Standard matrix multiplication

## Formula and calculation

For each output entry, multiply matching elements along the shared dimension `k` and sum the products.

```text
output[i,j] = sum_k A[i,k] * B[k,j]
```

## Inputs and output

| Argument | Name | Type | Small | Medium | Large |
| --- | --- | --- | --- | --- | --- |
| `inputs[0]` | `A` | float32 | `[1, 5]` | `[31, 17]` | `[2048, 8192]` |
| `inputs[1]` | `B` | float32 | `[5, 2]` | `[17, 35]` | `[8192, 4096]` |
| `output` | `output` | float32 | `[1, 2]` | `[31, 35]` | `[2048, 4096]` |

## CUDA implementation

Implement `void solve(const Tensor* inputs, Tensor output, cudaStream_t stream)` in `solution.cu`. Launch kernels on `stream` and leave all inputs unchanged. Use the runtime tensor dimensions and write all `output.count` elements for every listed shape.
