# 1/40 LayerNorm

## Formula and calculation

Compute the mean and population variance for each row, then scale and shift each column.

```text
R = x[b,:]
m = mean(R)
var = mean((R - m)^2)
z = (x[b,j] - m) / sqrt(var + 1e-5)
output[b,j] = z * ln.weight[j] + ln.bias[j]
```

## Inputs and output

| Argument | Name | Type | Small | Medium | Large (bench) | Large (check) |
| --- | --- | --- | --- | --- | --- | --- |
| `inputs[0]` | `x` | float32 | `[2, 7]` | `[5, 513]` | `[4096, 393216]` | `[256, 393216]` |
| `inputs[1]` | `ln.weight` | float32 | `[7]` | `[513]` | `[393216]` | `[393216]` |
| `inputs[2]` | `ln.bias` | float32 | `[7]` | `[513]` | `[393216]` | `[393216]` |
| `output` | `output` | float32 | `[2, 7]` | `[5, 513]` | `[4096, 393216]` | `[256, 393216]` |

## CUDA implementation

Implement `void solve(const Tensor* inputs, Tensor output, cudaStream_t stream)` in `solution.cu`. Launch kernels on `stream` and leave all inputs unchanged. Use the runtime tensor dimensions and write all `output.count` elements for every listed shape.
