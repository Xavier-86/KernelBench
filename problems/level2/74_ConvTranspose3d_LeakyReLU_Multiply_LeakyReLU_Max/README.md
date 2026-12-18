# 2/74 ConvTranspose3d LeakyReLU Multiply LeakyReLU Max

Apply NCDHW transposed convolution using `conv_transpose.weight` with kernel 3×3×3, stride 2×2×2, padding 1×1×1 and dilation 1×1×1. Use 1 group. Set output padding to 1×1×1. Add `conv_transpose.bias` per output channel. Apply leaky ReLU, multiply by `multiplier` per channel and apply leaky ReLU again. Use a negative slope of 0.2 both times. Apply max pooling per sample and channel with kernel 2×2×2, stride 2×2×2, padding 0×0×0 and dilation 1×1×1.

## Inputs and output

| Argument | Name | Type | Shape |
| --- | --- | --- | --- |
| `inputs[0]` | `x` | float32 | `[2, 16, 12, 12, 12]` |
| `inputs[1]` | `multiplier` | float32 | `[32, 1, 1, 1]` |
| `inputs[2]` | `conv_transpose.weight` | float32 | `[16, 32, 3, 3, 3]` |
| `inputs[3]` | `conv_transpose.bias` | float32 | `[32]` |
| `output` | `output` | float32 | `[2, 32, 12, 12, 12]` |

## CUDA implementation

Implement `void solve(const Tensor* inputs, Tensor output, cudaStream_t stream)` in `solution.cu`. Launch kernels on `stream` and leave all inputs unchanged. Shapes are per instance. For each instance `b`, read each tensor at offset `b * tensor.count` and write `output.count` elements at offset `b * output.count`. Process all `output.instances` instances independently.
