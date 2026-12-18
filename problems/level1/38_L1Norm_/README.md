# 1/38 L1Norm

## Formula and calculation

Divide each element by the mean absolute value of its row, `sum(abs(row)) / 257`.

```text
m = sum_j abs(x[b,j]) / 257
output[b,j] = x[b,j] / m
```

## Inputs and output

| Argument | Name | Type | Shape |
| --- | --- | --- | --- |
| `inputs[0]` | `x` | float32 | `[2, 257]` |
| `output` | `output` | float32 | `[2, 257]` |

## CUDA implementation

Implement `void solve(const Tensor* inputs, Tensor output, cudaStream_t stream)` in `solution.cu`. Launch kernels on `stream` and leave all inputs unchanged. Shapes are per instance. For each instance `b`, read each tensor at offset `b * tensor.count` and write `output.count` elements at offset `b * output.count`. Process all `output.instances` instances independently.
