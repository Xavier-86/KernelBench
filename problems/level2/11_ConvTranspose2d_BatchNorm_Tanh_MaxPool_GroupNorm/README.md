# 2/11 ConvTranspose2d BatchNorm Tanh MaxPool GroupNorm

Apply NCHW transposed convolution using `conv_transpose.weight` with kernel 5×5, stride 1×1, padding 1×1 and dilation 1×1. Use 1 group. Set output padding to 0×0. Add `conv_transpose.bias` per output channel. Apply batch normalization and tanh. Apply max pooling per sample and channel with kernel 2×2, stride 2×2, padding 0×0 and dilation 1×1. Apply group normalization with 8 groups.

Use the supplied running mean and variance for each channel or feature, then apply the normalization weight and bias. Ignore the batch counter. Normalize each contiguous group of channels or features within a sample, including any spatial axes. Apply the supplied normalization weight and bias per channel or feature. Use `(v - mean) / sqrt(variance + 1e-5)` with population variance before any affine transform.

## Inputs and output

| Argument | Name | Type | Shape |
| --- | --- | --- | --- |
| `inputs[0]` | `x` | float32 | `[2, 64, 12, 12]` |
| `inputs[1]` | `conv_transpose.weight` | float32 | `[64, 128, 5, 5]` |
| `inputs[2]` | `conv_transpose.bias` | float32 | `[128]` |
| `inputs[3]` | `batch_norm.weight` | float32 | `[128]` |
| `inputs[4]` | `batch_norm.bias` | float32 | `[128]` |
| `inputs[5]` | `batch_norm.running_mean` | float32 | `[128]` |
| `inputs[6]` | `batch_norm.running_var` | float32 | `[128]` |
| `inputs[7]` | `batch_norm.num_batches_tracked` | int64 | scalar |
| `inputs[8]` | `group_norm.weight` | float32 | `[128]` |
| `inputs[9]` | `group_norm.bias` | float32 | `[128]` |
| `output` | `output` | float32 | `[2, 128, 7, 7]` |

## CUDA implementation

Implement `void solve(const Tensor* inputs, Tensor output, cudaStream_t stream)` in `solution.cu`. Launch kernels on `stream` and leave all inputs unchanged. Shapes are per instance. For each instance `b`, read each tensor at offset `b * tensor.count` and write `output.count` elements at offset `b * output.count`. Process all `output.instances` instances independently.
