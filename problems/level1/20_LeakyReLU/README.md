# 1/20 LeakyReLU

## Formula and calculation

Compare each input element with zero. Keep nonnegative values and multiply negative values by `0.01`.

```text
v = x[i]
output[i] = v if v >= 0, otherwise 0.01 * v
```

**Worked example**

```text
x      = [-2, 0, 3]
output = [-0.02, 0, 3]
```

Only the first value changes because `0.01 * (-2) = -0.02`.

## Inputs and output

| Argument | Name | Type | Bench shape | Check shape |
| --- | --- | --- | --- | --- |
| `inputs[0]` | `x` | float32 | `[4096, 393216]` | `[256, 393216]` |
| `output` | `output` | float32 | `[4096, 393216]` | `[256, 393216]` |

## CUDA implementation

Implement `void solve(const Tensor* inputs, Tensor output, cudaStream_t stream)` in `solution.cu`. Launch kernels on `stream` and leave all inputs unchanged. Use the runtime tensor dimensions and write all `output.count` elements for every listed shape.
