# 2/10 ConvTranspose2d MaxPool Hardtanh Mean Tanh

Apply NCHW transposed convolution using `conv_transpose.weight` with kernel 3×3, stride 1×1, padding 1×1 and dilation 1×1. Use 1 group. Set output padding to 0×0. Add `conv_transpose.bias` per output channel. Apply max pooling per sample and channel with kernel 2×2, stride 2×2, padding 0×0 and dilation 1×1. Clamp to `[-1, 1]`, average over height and width for each channel and apply tanh.

## Inputs and output

| Argument | Name | Type | Shape |
| --- | --- | --- | --- |
| `inputs[0]` | `x` | float32 | `[2, 64, 12, 12]` |
| `inputs[1]` | `conv_transpose.weight` | float32 | `[64, 64, 3, 3]` |
| `inputs[2]` | `conv_transpose.bias` | float32 | `[64]` |
| `output` | `output` | float32 | `[2, 64, 1, 1]` |

## CUDA implementation

Implement `void solve(const Tensor* inputs, Tensor output, cudaStream_t stream)` in `solution.cu`. Launch kernels on `stream` and leave all inputs unchanged. Shapes are per instance. For each instance `b`, read each tensor at offset `b * tensor.count` and write `output.count` elements at offset `b * output.count`. Process all `output.instances` instances independently.
