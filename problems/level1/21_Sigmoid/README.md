# 1/21 Sigmoid

Apply the sigmoid function `1 / (1 + exp(-x))` elementwise.

## Inputs and output

| Argument | Name | Type | Small | Medium | Large (bench) | Large (check) |
| --- | --- | --- | --- | --- | --- | --- |
| `inputs[0]` | `x` | float32 | `[1]` | `[513]` | `[4096, 393216]` | `[256, 393216]` |
| `output` | `output` | float32 | `[1]` | `[513]` | `[4096, 393216]` | `[256, 393216]` |

## CUDA implementation

Implement `void solve(const Tensor* inputs, Tensor output, cudaStream_t stream)` in `solution.cu`. Launch kernels on `stream` and leave all inputs unchanged. Use the runtime tensor dimensions and write all `output.count` elements for every listed shape.
