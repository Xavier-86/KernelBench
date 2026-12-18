# 2/42 ConvTranspose2d GlobalAvgPool BiasAdd LogSumExp Sum Multiply

Apply NCHW transposed convolution using `conv_transpose.weight` with kernel 3×3, stride 1×1, padding 0×0 and dilation 1×1. Use 1 group. Set output padding to 0×0. Add `conv_transpose.bias` per output channel. Average over height and width, then add `bias` per channel. Compute log-sum-exp across channels, sum over the resulting singleton axis and multiply by 10.

## Inputs and output

| Argument | Name | Type | Shape |
| --- | --- | --- | --- |
| `inputs[0]` | `x` | float32 | `[2, 64, 12, 12]` |
| `inputs[1]` | `bias` | float32 | `[128, 1, 1]` |
| `inputs[2]` | `conv_transpose.weight` | float32 | `[64, 128, 3, 3]` |
| `inputs[3]` | `conv_transpose.bias` | float32 | `[128]` |
| `output` | `output` | float32 | `[2, 1]` |

## CUDA implementation

Implement `void solve(const Tensor* inputs, Tensor output, cudaStream_t stream)` in `solution.cu`. Launch kernels on `stream` and leave all inputs unchanged. Shapes are per instance. For each instance `b`, read each tensor at offset `b * tensor.count` and write `output.count` elements at offset `b * output.count`. Process all `output.instances` instances independently.
