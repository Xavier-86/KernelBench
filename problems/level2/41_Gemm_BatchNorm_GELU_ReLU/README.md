# 2/41 Gemm BatchNorm GELU ReLU

Compute `x @ gemm.weightᵀ + gemm.bias` for each row. Apply batch normalization, GELU and ReLU in order.

Use the supplied running mean and variance for each channel or feature, then apply the normalization weight and bias. Ignore the batch counter. Use `(v - mean) / sqrt(variance + 1e-5)` with population variance before any affine transform. Use `GELU(v) = 0.5 * v * (1 + erf(v / sqrt(2)))`.

## Inputs and output

| Argument | Name | Type | Shape |
| --- | --- | --- | --- |
| `inputs[0]` | `x` | float32 | `[2, 128]` |
| `inputs[1]` | `gemm.weight` | float32 | `[1024, 128]` |
| `inputs[2]` | `gemm.bias` | float32 | `[1024]` |
| `inputs[3]` | `batch_norm.weight` | float32 | `[1024]` |
| `inputs[4]` | `batch_norm.bias` | float32 | `[1024]` |
| `inputs[5]` | `batch_norm.running_mean` | float32 | `[1024]` |
| `inputs[6]` | `batch_norm.running_var` | float32 | `[1024]` |
| `inputs[7]` | `batch_norm.num_batches_tracked` | int64 | scalar |
| `output` | `output` | float32 | `[2, 1024]` |

## CUDA implementation

Implement `void solve(const Tensor* inputs, Tensor output, cudaStream_t stream)` in `solution.cu`. Launch kernels on `stream` and leave all inputs unchanged. Shapes are per instance. For each instance `b`, read each tensor at offset `b * tensor.count` and write `output.count` elements at offset `b * output.count`. Process all `output.instances` instances independently.
