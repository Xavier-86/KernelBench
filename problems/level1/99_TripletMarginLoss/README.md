# 1/99 TripletMarginLoss

For each row, define `d(v) = sqrt(sum((anchor - v + 1e-6)²))`. Write the mean of `max(0, d(positive) + 1 - d(negative))` over the two rows.

## Inputs and output

| Argument | Name | Type | Shape |
| --- | --- | --- | --- |
| `inputs[0]` | `anchor` | float32 | `[2, 128]` |
| `inputs[1]` | `positive` | float32 | `[2, 128]` |
| `inputs[2]` | `negative` | float32 | `[2, 128]` |
| `output` | `output` | float32 | scalar |

## CUDA implementation

Implement `void solve(const Tensor* inputs, Tensor output, cudaStream_t stream)` in `solution.cu`. Launch kernels on `stream` and leave all inputs unchanged. Shapes are per instance. For each instance `b`, read each tensor at offset `b * tensor.count` and write `output.count` elements at offset `b * output.count`. Process all `output.instances` instances independently.
