# 2/95 Matmul Add Swish Tanh GELU Hardtanh

Compute `x @ matmul.weightᵀ + matmul.bias` for each row. Add `add_value` per feature, then apply Swish, tanh and GELU in order. Clamp to `[-1, 1]`.

Use `GELU(v) = 0.5 * v * (1 + erf(v / sqrt(2)))`. Use `Swish(v) = v * sigmoid(v)`.

## Inputs and output

| Argument | Name | Type | Shape |
| --- | --- | --- | --- |
| `inputs[0]` | `x` | float32 | `[2, 128]` |
| `inputs[1]` | `add_value` | float32 | `[1024]` |
| `inputs[2]` | `matmul.weight` | float32 | `[1024, 128]` |
| `inputs[3]` | `matmul.bias` | float32 | `[1024]` |
| `output` | `output` | float32 | `[2, 1024]` |

## CUDA implementation

Implement `void solve(const Tensor* inputs, Tensor output, cudaStream_t stream)` in `solution.cu`. Launch kernels on `stream` and leave all inputs unchanged. Shapes are per instance. For each instance `b`, read each tensor at offset `b * tensor.count` and write `output.count` elements at offset `b * output.count`. Process all `output.instances` instances independently.
