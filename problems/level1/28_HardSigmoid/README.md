# 1/28 HardSigmoid

## Formula and calculation

Apply the function independently at every index `i`. Preserve the input shape.

```text
v = x[i]
output[i] = min(1, max(0, (v + 3) / 6))
```

**Worked example**

```text
x      = [-2, 0, 3]
output ≈ [0.1667, 0.5000, 1.0000]
```

## Inputs and output

| Argument | Name | Type | Bench shape | Check shape |
| --- | --- | --- | --- | --- |
| `inputs[0]` | `x` | float32 | `[4096, 393216]` | `[256, 393216]` |
| `output` | `output` | float32 | `[4096, 393216]` | `[256, 393216]` |

## CUDA implementation

Implement `void solve(const Tensor* inputs, Tensor output, cudaStream_t stream)` in `solution.cu`. Launch kernels on `stream` and leave all inputs unchanged. Use the runtime tensor dimensions and write all `output.count` elements for every listed shape.
