# 2/26 ConvTranspose3d Add HardSwish

Apply NCDHW transposed convolution using `conv_transpose.weight` with kernel 3×3×3, stride 2×2×2, padding 1×1×1 and dilation 1×1×1. Use 1 group. Set output padding to 1×1×1. Add `conv_transpose.bias` per output channel. Add `add_input` elementwise to obtain `z`. Write `z * HardSwish(z)`. The separate `bias` input is unused.

Use `HardSwish(v) = v * clamp((v + 3) / 6, 0, 1)`.

## Inputs and output

| Argument | Name | Type | Shape |
| --- | --- | --- | --- |
| `inputs[0]` | `x` | float32 | `[2, 32, 12, 12, 12]` |
| `inputs[1]` | `add_input` | float32 | `[2, 64, 24, 24, 24]` |
| `inputs[2]` | `bias` | float32 | `[64, 1, 1, 1, 1]` |
| `inputs[3]` | `conv_transpose.weight` | float32 | `[32, 64, 3, 3, 3]` |
| `inputs[4]` | `conv_transpose.bias` | float32 | `[64]` |
| `output` | `output` | float32 | `[2, 64, 24, 24, 24]` |

## CUDA implementation

Implement `void solve(const Tensor* inputs, Tensor output, cudaStream_t stream)` in `solution.cu`. Launch kernels on `stream` and leave all inputs unchanged. Shapes are per instance. For each instance `b`, read each tensor at offset `b * tensor.count` and write `output.count` elements at offset `b * output.count`. Process all `output.instances` instances independently.
