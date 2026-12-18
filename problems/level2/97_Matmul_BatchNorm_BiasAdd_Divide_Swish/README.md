# 2/97 Matmul BatchNorm BiasAdd Divide Swish

Compute `x @ matmul.weightᵀ + matmul.bias` for each row. Apply batch normalization, add `bias[0]`, divide by 1 and apply Swish.

Use the supplied running mean and variance for each channel or feature, then apply the normalization weight and bias. Ignore the batch counter. Use `(v - mean) / sqrt(variance + 1e-5)` with population variance before any affine transform. Use `Swish(v) = v * sigmoid(v)`.

## Inputs and output

| Argument | Name | Type | Shape |
| --- | --- | --- | --- |
| `inputs[0]` | `x` | float32 | `[2, 128]` |
| `inputs[1]` | `bias` | float32 | `[1]` |
| `inputs[2]` | `matmul.weight` | float32 | `[1024, 128]` |
| `inputs[3]` | `matmul.bias` | float32 | `[1024]` |
| `inputs[4]` | `bn.weight` | float32 | `[1024]` |
| `inputs[5]` | `bn.bias` | float32 | `[1024]` |
| `inputs[6]` | `bn.running_mean` | float32 | `[1024]` |
| `inputs[7]` | `bn.running_var` | float32 | `[1024]` |
| `inputs[8]` | `bn.num_batches_tracked` | int64 | scalar |
| `output` | `output` | float32 | `[2, 1024]` |

## CUDA implementation

Implement `void solve(const Tensor* inputs, Tensor output, cudaStream_t stream)` in `solution.cu`. Launch kernels on `stream` and leave all inputs unchanged. Shapes are per instance. For each instance `b`, read each tensor at offset `b * tensor.count` and write `output.count` elements at offset `b * output.count`. Process all `output.instances` instances independently.
