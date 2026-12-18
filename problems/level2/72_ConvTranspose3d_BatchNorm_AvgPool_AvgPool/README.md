# 2/72 ConvTranspose3d BatchNorm AvgPool AvgPool

Apply NCDHW transposed convolution using `conv_transpose.weight` with kernel 3×3×3, stride 2×2×2, padding 1×1×1 and dilation 1×1×1. Use 1 group. Set output padding to 0×0×0. Add `conv_transpose.bias` per output channel. Apply batch normalization. Apply average pooling per sample and channel with kernel 2×2×2, stride 2×2×2, padding 0×0×0 and dilation 1×1×1. Apply average pooling per sample and channel with kernel 2×2×2, stride 2×2×2, padding 0×0×0 and dilation 1×1×1.

Use the supplied running mean and variance for each channel or feature, then apply the normalization weight and bias. Ignore the batch counter. Use `(v - mean) / sqrt(variance + 1e-5)` with population variance before any affine transform.

## Inputs and output

| Argument | Name | Type | Shape |
| --- | --- | --- | --- |
| `inputs[0]` | `x` | float32 | `[2, 3, 12, 12, 12]` |
| `inputs[1]` | `conv_transpose.weight` | float32 | `[3, 16, 3, 3, 3]` |
| `inputs[2]` | `conv_transpose.bias` | float32 | `[16]` |
| `inputs[3]` | `batch_norm.weight` | float32 | `[16]` |
| `inputs[4]` | `batch_norm.bias` | float32 | `[16]` |
| `inputs[5]` | `batch_norm.running_mean` | float32 | `[16]` |
| `inputs[6]` | `batch_norm.running_var` | float32 | `[16]` |
| `inputs[7]` | `batch_norm.num_batches_tracked` | int64 | scalar |
| `output` | `output` | float32 | `[2, 16, 5, 5, 5]` |

## CUDA implementation

Implement `void solve(const Tensor* inputs, Tensor output, cudaStream_t stream)` in `solution.cu`. Launch kernels on `stream` and leave all inputs unchanged. Shapes are per instance. For each instance `b`, read each tensor at offset `b * tensor.count` and write `output.count` elements at offset `b * output.count`. Process all `output.instances` instances independently.
