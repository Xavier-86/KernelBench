# 1/47 Sum reduction over a dimension

## Formula and calculation

Reduce axis 1 independently for each batch and column. Keep the reduced axis at size one.

```text
output[b,0,j] = sum_k x[b,k,j]
```

## Inputs and output

| Argument | Name | Type | Small | Medium | Large (bench) | Large (check) |
| --- | --- | --- | --- | --- | --- | --- |
| `inputs[0]` | `x` | float32 | `[1, 1, 3]` | `[3, 17, 33]` | `[128, 4096, 4095]` | `[8, 4096, 4095]` |
| `output` | `output` | float32 | `[1, 1, 3]` | `[3, 1, 33]` | `[128, 1, 4095]` | `[8, 1, 4095]` |

## CUDA implementation

Implement `void solve(const Tensor* inputs, Tensor output, cudaStream_t stream)` in `solution.cu`. Launch kernels on `stream` and leave all inputs unchanged. Use the runtime tensor dimensions and write all `output.count` elements for every listed shape.
