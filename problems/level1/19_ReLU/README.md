# 1/19 ReLU

## Formula and calculation

Apply the function independently at every index `i`. Preserve the input shape. The checker requires exact values.

```text
v = x[i]
output[i] = max(0, v)
```

**Worked example**

```text
x      = [-2, 0, 3]
output = [0, 0, 3]
```

## Inputs and output

| Argument | Name | Type | Small | Medium | Large (bench) | Large (check) |
| --- | --- | --- | --- | --- | --- | --- |
| `inputs[0]` | `x` | float32 | `[1]` | `[257]` | `[4778, 393216]` | `[299, 393216]` |
| `output` | `output` | float32 | `[1]` | `[257]` | `[4778, 393216]` | `[299, 393216]` |

## CUDA implementation

Implement `void solve(const Tensor* inputs, Tensor output, cudaStream_t stream)` in `solution.cu`. Launch kernels on `stream` and leave all inputs unchanged. Use the runtime tensor dimensions and write all `output.count` elements for every listed shape.
