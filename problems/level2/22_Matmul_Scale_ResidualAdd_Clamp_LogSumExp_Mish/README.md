# 2/22 Matmul Scale ResidualAdd Clamp LogSumExp Mish

Compute `x @ matmul.weightᵀ + matmul.bias` for each row. Double the result and add it to itself. Clamp to `[-10, 10]` and compute the log-sum-exp of each row. For each such value `s`, write `s * Mish(s)`.

Use `Mish(v) = v * tanh(log(1 + exp(v)))`.

## Inputs and output

| Argument | Name | Type | Shape |
| --- | --- | --- | --- |
| `inputs[0]` | `x` | float32 | `[2, 128]` |
| `inputs[1]` | `matmul.weight` | float32 | `[128, 128]` |
| `inputs[2]` | `matmul.bias` | float32 | `[128]` |
| `output` | `output` | float32 | `[2, 1]` |

## CUDA implementation

Implement `void solve(const Tensor* inputs, Tensor output, cudaStream_t stream)` in `solution.cu`. Launch kernels on `stream` and leave all inputs unchanged. Shapes are per instance. For each instance `b`, read each tensor at offset `b * tensor.count` and write `output.count` elements at offset `b * output.count`. Process all `output.instances` instances independently.
