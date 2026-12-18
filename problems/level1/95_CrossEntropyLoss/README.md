# 1/95 CrossEntropyLoss

## Formula and calculation

For each row, subtract its largest logit and compute the negative log probability of the target class. Average the two losses.

```text
m = max_j predictions[b,j]
z[j] = predictions[b,j] - m
loss[b] = log(sum_j exp(z[j])) - z[targets[b]]
output = (loss[0] + loss[1]) / 2
```

## Inputs and output

| Argument | Name | Type | Shape |
| --- | --- | --- | --- |
| `inputs[0]` | `predictions` | float32 | `[2, 128]` |
| `inputs[1]` | `targets` | int64 | `[2]` |
| `output` | `output` | float32 | scalar |

## CUDA implementation

Implement `void solve(const Tensor* inputs, Tensor output, cudaStream_t stream)` in `solution.cu`. Launch kernels on `stream` and leave all inputs unchanged. Shapes are per instance. For each instance `b`, read each tensor at offset `b * tensor.count` and write `output.count` elements at offset `b * output.count`. Process all `output.instances` instances independently.
