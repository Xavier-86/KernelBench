# 1/35 GroupNorm

Split each sample into eight groups of two consecutive channels. Compute the mean and population variance over each group including both spatial axes. Write `(x - mean) / sqrt(variance + 1e-5) * gn.weight[c] + gn.bias[c]` for channel `c`.

## Inputs and output

| Argument | Name | Type | Shape |
| --- | --- | --- | --- |
| `inputs[0]` | `x` | float32 | `[2, 16, 32, 33]` |
| `inputs[1]` | `gn.weight` | float32 | `[16]` |
| `inputs[2]` | `gn.bias` | float32 | `[16]` |
| `output` | `output` | float32 | `[2, 16, 32, 33]` |

## CUDA implementation

Implement `void solve(const Tensor* inputs, Tensor output, cudaStream_t stream)` in `solution.cu`. Launch kernels on `stream` and leave all inputs unchanged. Shapes are per instance. For each instance `b`, read each tensor at offset `b * tensor.count` and write `output.count` elements at offset `b * output.count`. Process all `output.instances` instances independently.
