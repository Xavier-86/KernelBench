# 2/58 ConvTranspose3d LogSumExp HardSwish Subtract Clamp

Apply NCDHW transposed convolution using `conv_transpose.weight` with kernel 3×3×3, stride 2×2×2, padding 1×1×1 and dilation 1×1×1. Use 1 group. Set output padding to 0×0×0. Add `conv_transpose.bias` per output channel. Compute log-sum-exp across channels at each spatial position to obtain `s`. Write `clamp(s * sigmoid(s + 3) / 6 - bias[0], -1, 1)`.

## Inputs and output

| Argument | Name | Type | Shape |
| --- | --- | --- | --- |
| `inputs[0]` | `x` | float32 | `[2, 3, 12, 12, 12]` |
| `inputs[1]` | `bias` | float32 | `[1, 1, 1, 1]` |
| `inputs[2]` | `conv_transpose.weight` | float32 | `[3, 16, 3, 3, 3]` |
| `inputs[3]` | `conv_transpose.bias` | float32 | `[16]` |
| `output` | `output` | float32 | `[2, 1, 23, 23, 23]` |

## CUDA implementation

Implement `void solve(const Tensor* inputs, Tensor output, cudaStream_t stream)` in `solution.cu`. Launch kernels on `stream` and leave all inputs unchanged. Shapes are per instance. For each instance `b`, read each tensor at offset `b * tensor.count` and write `output.count` elements at offset `b * output.count`. Process all `output.instances` instances independently.
