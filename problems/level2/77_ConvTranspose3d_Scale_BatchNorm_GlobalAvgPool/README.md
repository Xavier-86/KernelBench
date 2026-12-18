# 2/77 ConvTranspose3d Scale BatchNorm GlobalAvgPool

Apply NCDHW transposed convolution using `conv_transpose.weight` with kernel 5×5×5, stride 1×1×1, padding 0×0×0 and dilation 1×1×1. Use 1 group. Set output padding to 0×0×0. Add `conv_transpose.bias` per output channel. Multiply by 2, apply batch normalization and average over the spatial axes per sample and channel.

Use the supplied running mean and variance for each channel or feature, then apply the normalization weight and bias. Ignore the batch counter. Use `(v - mean) / sqrt(variance + 1e-5)` with population variance before any affine transform.

## Inputs and output

| Argument | Name | Type | Shape |
| --- | --- | --- | --- |
| `inputs[0]` | `x` | float32 | `[2, 64, 12, 12, 12]` |
| `inputs[1]` | `conv_transpose.weight` | float32 | `[64, 128, 5, 5, 5]` |
| `inputs[2]` | `conv_transpose.bias` | float32 | `[128]` |
| `inputs[3]` | `batch_norm.weight` | float32 | `[128]` |
| `inputs[4]` | `batch_norm.bias` | float32 | `[128]` |
| `inputs[5]` | `batch_norm.running_mean` | float32 | `[128]` |
| `inputs[6]` | `batch_norm.running_var` | float32 | `[128]` |
| `inputs[7]` | `batch_norm.num_batches_tracked` | int64 | scalar |
| `output` | `output` | float32 | `[2, 128, 1, 1, 1]` |

## CUDA implementation

Implement `void solve(const Tensor* inputs, Tensor output, cudaStream_t stream)` in `solution.cu`. Launch kernels on `stream` and leave all inputs unchanged. Shapes are per instance. For each instance `b`, read each tensor at offset `b * tensor.count` and write `output.count` elements at offset `b * output.count`. Process all `output.instances` instances independently.
