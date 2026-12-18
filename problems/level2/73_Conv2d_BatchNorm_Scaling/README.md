# 2/73 Conv2d BatchNorm Scaling

Apply NCHW cross-correlation using `conv.weight` with kernel 3×3, stride 1×1, padding 0×0 and dilation 1×1. Use 1 group. Add `conv.bias` per output channel. Apply batch normalization and multiply by 2.

Use the supplied running mean and variance for each channel or feature, then apply the normalization weight and bias. Ignore the batch counter. Use `(v - mean) / sqrt(variance + 1e-5)` with population variance before any affine transform.

## Inputs and output

| Argument | Name | Type | Shape |
| --- | --- | --- | --- |
| `inputs[0]` | `x` | float32 | `[2, 8, 12, 12]` |
| `inputs[1]` | `conv.weight` | float32 | `[64, 8, 3, 3]` |
| `inputs[2]` | `conv.bias` | float32 | `[64]` |
| `inputs[3]` | `bn.weight` | float32 | `[64]` |
| `inputs[4]` | `bn.bias` | float32 | `[64]` |
| `inputs[5]` | `bn.running_mean` | float32 | `[64]` |
| `inputs[6]` | `bn.running_var` | float32 | `[64]` |
| `inputs[7]` | `bn.num_batches_tracked` | int64 | scalar |
| `output` | `output` | float32 | `[2, 64, 10, 10]` |

## CUDA implementation

Implement `void solve(const Tensor* inputs, Tensor output, cudaStream_t stream)` in `solution.cu`. Launch kernels on `stream` and leave all inputs unchanged. Shapes are per instance. For each instance `b`, read each tensor at offset `b * tensor.count` and write `output.count` elements at offset `b * output.count`. Process all `output.instances` instances independently.
