# 2/38 ConvTranspose3d AvgPool Clamp Softmax Multiply

Apply average pooling per sample and channel with kernel 2×2×2, stride 2×2×2, padding 0×0×0 and dilation 1×1×1. Apply NCDHW transposed convolution using `conv_transpose.weight` with kernel 3×3×3, stride 2×2×2, padding 1×1×1 and dilation 1×1×1. Use 1 group. Set output padding to 1×1×1. Add `conv_transpose.bias` per output channel. Clamp to `[0, 1]`. Apply softmax over all 1728 spatial positions independently for each sample and channel. Multiply by `scale` per channel.

## Inputs and output

| Argument | Name | Type | Shape |
| --- | --- | --- | --- |
| `inputs[0]` | `x` | float32 | `[2, 32, 12, 12, 12]` |
| `inputs[1]` | `scale` | float32 | `[1, 64, 1, 1, 1]` |
| `inputs[2]` | `conv_transpose.weight` | float32 | `[32, 64, 3, 3, 3]` |
| `inputs[3]` | `conv_transpose.bias` | float32 | `[64]` |
| `output` | `output` | float32 | `[2, 64, 12, 12, 12]` |

## CUDA implementation

Implement `void solve(const Tensor* inputs, Tensor output, cudaStream_t stream)` in `solution.cu`. Launch kernels on `stream` and leave all inputs unchanged. Shapes are per instance. For each instance `b`, read each tensor at offset `b * tensor.count` and write `output.count` elements at offset `b * output.count`. Process all `output.instances` instances independently.
