# 2/64 Gemm LogSumExp LeakyReLU LeakyReLU GELU GELU

Compute `x @ linear.weightᵀ + linear.bias` for each row. Compute the log-sum-exp of each row. Apply leaky ReLU twice with negative slope 0.01, then apply GELU twice.

Use `GELU(v) = 0.5 * v * (1 + erf(v / sqrt(2)))`.

## Inputs and output

| Argument | Name | Type | Shape |
| --- | --- | --- | --- |
| `inputs[0]` | `x` | float32 | `[2, 128]` |
| `inputs[1]` | `linear.weight` | float32 | `[1024, 128]` |
| `inputs[2]` | `linear.bias` | float32 | `[1024]` |
| `output` | `output` | float32 | `[2, 1]` |

## CUDA implementation

Implement `void solve(const Tensor* inputs, Tensor output, cudaStream_t stream)` in `solution.cu`. Launch kernels on `stream` and leave all inputs unchanged. Shapes are per instance. For each instance `b`, read each tensor at offset `b * tensor.count` and write `output.count` elements at offset `b * output.count`. Process all `output.instances` instances independently.
