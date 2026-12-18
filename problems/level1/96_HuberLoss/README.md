# 1/96 HuberLoss

Let `d = abs(predictions - targets)`. Average `0.5 * d²` for `d < 1` and `d - 0.5` otherwise over all elements.

## Inputs and output

| Argument | Name | Type | Shape |
| --- | --- | --- | --- |
| `inputs[0]` | `predictions` | float32 | `[2, 128]` |
| `inputs[1]` | `targets` | float32 | `[2, 128]` |
| `output` | `output` | float32 | scalar |

## CUDA implementation

Implement `void solve(const Tensor* inputs, Tensor output, cudaStream_t stream)` in `solution.cu`. Launch kernels on `stream` and leave all inputs unchanged. Shapes are per instance. For each instance `b`, read each tensor at offset `b * tensor.count` and write `output.count` elements at offset `b * output.count`. Process all `output.instances` instances independently.
