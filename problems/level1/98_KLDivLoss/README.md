# 1/98 KLDivLoss

## Formula and calculation

Use natural logarithms of both probability tensors. Sum the contributions across all classes and divide by the number of rows.

```text
loss = targets * (log(targets) - log(predictions))
output = sum_(b,j) loss[b,j] / 2
```

## Inputs and output

| Argument | Name | Type | Shape |
| --- | --- | --- | --- |
| `inputs[0]` | `predictions` | float32 | `[2, 128]` |
| `inputs[1]` | `targets` | float32 | `[2, 128]` |
| `output` | `output` | float32 | scalar |

## CUDA implementation

Implement `void solve(const Tensor* inputs, Tensor output, cudaStream_t stream)` in `solution.cu`. Launch kernels on `stream` and leave all inputs unchanged. Shapes are per instance. For each instance `b`, read each tensor at offset `b * tensor.count` and write `output.count` elements at offset `b * output.count`. Process all `output.instances` instances independently.
