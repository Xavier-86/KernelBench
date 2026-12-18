# 1/21 Sigmoid

## Formula and calculation

Apply the function independently at every index `i`. Preserve the input shape.

```text
v = x[i]
output[i] = 1 / (1 + exp(-v))
```

**Worked example**

```text
x      = [-2, 0, 3]
output ≈ [0.1192, 0.5000, 0.9526]
```

## Inputs and output

| Argument | Name | Type | Small | Medium | Large (bench) | Large (check) |
| --- | --- | --- | --- | --- | --- | --- |
| `inputs[0]` | `x` | float32 | `[1]` | `[513]` | `[4096, 393216]` | `[256, 393216]` |
| `output` | `output` | float32 | `[1]` | `[513]` | `[4096, 393216]` | `[256, 393216]` |

## CUDA implementation

Implement `void solve(const Tensor* inputs, Tensor output, cudaStream_t stream)` in `solution.cu`. Launch kernels on `stream` and leave all inputs unchanged. Use the runtime tensor dimensions and write all `output.count` elements for every listed shape.
