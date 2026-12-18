# 1/94 MSELoss

## Formula and calculation

Square each prediction error and average over both rows and all columns.

```text
d = predictions - targets
output = sum_(b,j) d[b,j]^2 / 256
```

## Inputs and output

| Argument | Name | Type | Shape |
| --- | --- | --- | --- |
| `inputs[0]` | `predictions` | float32 | `[2, 128]` |
| `inputs[1]` | `targets` | float32 | `[2, 128]` |
| `output` | `output` | float32 | scalar |

## CUDA implementation

Implement `void solve(const Tensor* inputs, Tensor output, cudaStream_t stream)` in `solution.cu`. Launch kernels on `stream` and leave all inputs unchanged. Shapes are per instance. For each instance `b`, read each tensor at offset `b * tensor.count` and write `output.count` elements at offset `b * output.count`. Process all `output.instances` instances independently.
