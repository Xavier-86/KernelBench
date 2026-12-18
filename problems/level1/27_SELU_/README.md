# 1/27 SELU

## Formula and calculation

Apply the function independently at every index `i`. Preserve the input shape.

```text
v = x[i]
output[i] = 1.0507009873554805 * (v if v > 0 else 1.6732632423543772 * (exp(v) - 1))
```

**Worked example**

```text
x      = [-2, 0, 3]
output ≈ [-1.5202, 0.0000, 3.1521]
```

## Inputs and output

| Argument | Name | Type | Bench shape | Check shape |
| --- | --- | --- | --- | --- |
| `inputs[0]` | `x` | float32 | `[4096, 393216]` | `[256, 393216]` |
| `output` | `output` | float32 | `[4096, 393216]` | `[256, 393216]` |

## CUDA implementation

Implement `void solve(const Tensor* inputs, Tensor output, cudaStream_t stream)` in `solution.cu`. Launch kernels on `stream` and leave all inputs unchanged. Use the runtime tensor dimensions and write all `output.count` elements for every listed shape.
