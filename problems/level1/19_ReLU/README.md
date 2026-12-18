# 1/19 ReLU

Apply ReLU elementwise. Write `output[i] = max(0, x[i])` for every element. For example, `[-2, 0, 3]` produces `[0, 0, 3]`. The checker requires exact values.

## Inputs and output

| Argument | Name | Type | Small | Medium | Large (bench) | Large (check) |
| --- | --- | --- | --- | --- | --- | --- |
| `inputs[0]` | `x` | float32 | `[1]` | `[257]` | `[4778, 393216]` | `[299, 393216]` |
| `output` | `output` | float32 | `[1]` | `[257]` | `[4778, 393216]` | `[299, 393216]` |

## CUDA implementation

Implement `void solve(const Tensor* inputs, Tensor output, cudaStream_t stream)` in `solution.cu`. Launch kernels on `stream` and leave all inputs unchanged. Use the runtime tensor dimensions and write all `output.count` elements for every listed shape.
