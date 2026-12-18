# 1/23 Softmax

For each row, subtract its maximum, exponentiate each entry and divide by the sum of those exponentials. Each output row sums to one.

## Inputs and output

| Argument | Name | Type | Small | Medium | Large (bench) | Large (check) |
| --- | --- | --- | --- | --- | --- | --- |
| `inputs[0]` | `x` | float32 | `[2, 1]` | `[3, 257]` | `[4096, 393216]` | `[256, 393216]` |
| `output` | `output` | float32 | `[2, 1]` | `[3, 257]` | `[4096, 393216]` | `[256, 393216]` |

## CUDA implementation

Implement `void solve(const Tensor* inputs, Tensor output, cudaStream_t stream)` in `solution.cu`. Launch kernels on `stream` and leave all inputs unchanged. Use the runtime tensor dimensions and write all `output.count` elements for every listed shape.
