# 1/88 MinGPTNewGelu

Apply the tanh approximation to GELU elementwise. Write `0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x³)))`.

## Inputs and output

| Argument | Name | Type | Shape |
| --- | --- | --- | --- |
| `inputs[0]` | `x` | float32 | `[2, 257]` |
| `output` | `output` | float32 | `[2, 257]` |

## CUDA implementation

Implement `void solve(const Tensor* inputs, Tensor output, cudaStream_t stream)` in `solution.cu`. Launch kernels on `stream` and leave all inputs unchanged. Shapes are per instance. For each instance `b`, read each tensor at offset `b * tensor.count` and write `output.count` elements at offset `b * output.count`. Process all `output.instances` instances independently.
