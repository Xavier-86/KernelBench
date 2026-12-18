# 1/99 TripletMarginLoss

## Formula and calculation

Compute two Euclidean distances per row. Add epsilon to each coordinate difference before squaring. Apply the margin and average the losses.

```text
d(b,v) = sqrt(sum_j (anchor[b,j] - v[b,j] + 1e-6)^2)
loss[b] = max(0, d(b,positive) + 1 - d(b,negative))
output = (loss[0] + loss[1]) / 2
```

## Inputs and output

| Argument | Name | Type | Shape |
| --- | --- | --- | --- |
| `inputs[0]` | `anchor` | float32 | `[2, 128]` |
| `inputs[1]` | `positive` | float32 | `[2, 128]` |
| `inputs[2]` | `negative` | float32 | `[2, 128]` |
| `output` | `output` | float32 | scalar |

## CUDA implementation

Implement `void solve(const Tensor* inputs, Tensor output, cudaStream_t stream)` in `solution.cu`. Launch kernels on `stream` and leave all inputs unchanged. Shapes are per instance. For each instance `b`, read each tensor at offset `b * tensor.count` and write `output.count` elements at offset `b * output.count`. Process all `output.instances` instances independently.
