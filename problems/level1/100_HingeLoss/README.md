# 1/100 HingeLoss

## Formula and calculation

Broadcast the target vector over rows, compute each hinge penalty and average all four entries.

```text
loss[i,j] = max(0, 1 - predictions[i,j] * targets[j])
output = sum_(i,j) loss[i,j] / 4
```

## Inputs and output

| Argument | Name | Type | Shape |
| --- | --- | --- | --- |
| `inputs[0]` | `predictions` | float32 | `[2, 2]` |
| `inputs[1]` | `targets` | float32 | `[2]` |
| `output` | `output` | float32 | scalar |

## CUDA implementation

Implement `void solve(const Tensor* inputs, Tensor output, cudaStream_t stream)` in `solution.cu`. Launch kernels on `stream` and leave all inputs unchanged. Shapes are per instance. For each instance `b`, read each tensor at offset `b * tensor.count` and write `output.count` elements at offset `b * output.count`. Process all `output.instances` instances independently.
