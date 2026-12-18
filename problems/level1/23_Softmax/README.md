# 1/23 Softmax

## Formula and calculation

Normalize each row independently. Subtract the row maximum before exponentiation to avoid overflow.

```text
m = max_j x[i,j]
z[j] = x[i,j] - m
S = sum_j exp(z[j])
output[i,j] = exp(z[j]) / S
```

**Worked example**

```text
row = [1, 2, 3]
z = [-2, -1, 0]
S = exp(-2) + exp(-1) + 1 ≈ 1.5032
output ≈ [0.0900, 0.2447, 0.6652]
```

## Inputs and output

| Argument | Name | Type | Small | Medium | Large (bench) | Large (check) |
| --- | --- | --- | --- | --- | --- | --- |
| `inputs[0]` | `x` | float32 | `[2, 1]` | `[3, 257]` | `[4096, 393216]` | `[256, 393216]` |
| `output` | `output` | float32 | `[2, 1]` | `[3, 257]` | `[4096, 393216]` | `[256, 393216]` |

## CUDA implementation

Implement `void solve(const Tensor* inputs, Tensor output, cudaStream_t stream)` in `solution.cu`. Launch kernels on `stream` and leave all inputs unchanged. Use the runtime tensor dimensions and write all `output.count` elements for every listed shape.
