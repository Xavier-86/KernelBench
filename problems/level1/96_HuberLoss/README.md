# 1/96 HuberLoss

## Formula and calculation

Compute the absolute error, apply the quadratic or linear branch elementwise, then average.

```text
d = abs(predictions - targets)
loss = 0.5 * d^2 if d < 1, otherwise d - 0.5
output = sum_(b,j) loss[b,j] / 256
```

## Inputs and output

| Argument | Name | Type | Shape |
| --- | --- | --- | --- |
| `inputs[0]` | `predictions` | float32 | `[2, 128]` |
| `inputs[1]` | `targets` | float32 | `[2, 128]` |
| `output` | `output` | float32 | scalar |

## CUDA implementation

Implement `void solve(const Tensor* inputs, Tensor output, cudaStream_t stream)` in `solution.cu`. Launch kernels on `stream` and leave all inputs unchanged. Shapes are per instance. For each instance `b`, read each tensor at offset `b * tensor.count` and write `output.count` elements at offset `b * output.count`. Process all `output.instances` instances independently.
