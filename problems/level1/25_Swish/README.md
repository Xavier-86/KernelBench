# 1/25 Swish

## Formula and calculation

Apply the function independently at every index `i`. Preserve the input shape.

```text
v = x[i]
output[i] = v / (1 + exp(-v))
```

**Worked example**

```text
x      = [-2, 0, 3]
output ≈ [-0.2384, 0.0000, 2.8577]
```

## Inputs and output

| Argument | Name | Type | Bench shape | Check shape |
| --- | --- | --- | --- | --- |
| `inputs[0]` | `x` | float32 | `[4096, 393216]` | `[256, 393216]` |
| `output` | `output` | float32 | `[4096, 393216]` | `[256, 393216]` |

## CUDA implementation

Implement `void solve(const Tensor* inputs, Tensor output, cudaStream_t stream)` in `solution.cu`. Launch kernels on `stream` and leave all inputs unchanged. Use the runtime tensor dimensions and write all `output.count` elements for every listed shape.
