# 2/51 Gemm Subtract GlobalAvgPool LogSumExp GELU ResidualAdd

Compute `x @ gemm.weightᵀ + gemm.bias` for each row. Subtract `subtract` per feature and average each row. Log-sum-exp over the single remaining feature preserves this mean. Apply GELU and add the resulting scalar to every entry of the corresponding original row of `x`.

Use `GELU(v) = 0.5 * v * (1 + erf(v / sqrt(2)))`.

## Inputs and output

| Argument | Name | Type | Shape |
| --- | --- | --- | --- |
| `inputs[0]` | `x` | float32 | `[2, 128]` |
| `inputs[1]` | `subtract` | float32 | `[1024]` |
| `inputs[2]` | `gemm.weight` | float32 | `[1024, 128]` |
| `inputs[3]` | `gemm.bias` | float32 | `[1024]` |
| `output` | `output` | float32 | `[2, 128]` |

## CUDA implementation

Implement `void solve(const Tensor* inputs, Tensor output, cudaStream_t stream)` in `solution.cu`. Launch kernels on `stream` and leave all inputs unchanged. Shapes are per instance. For each instance `b`, read each tensor at offset `b * tensor.count` and write `output.count` elements at offset `b * output.count`. Process all `output.instances` instances independently.
