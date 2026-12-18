# 2/93 ConvTranspose2d Add Min GELU Multiply

Apply NCHW transposed convolution using `conv_transpose.weight` with kernel 4×4, stride 2×2, padding 0×0 and dilation 1×1. Use 1 group. Set output padding to 0×0. Add `conv_transpose.bias` per output channel. Add 0.5, take the elementwise minimum with zero, apply GELU and multiply by 2.

Use `GELU(v) = 0.5 * v * (1 + erf(v / sqrt(2)))`.

## Inputs and output

| Argument | Name | Type | Shape |
| --- | --- | --- | --- |
| `inputs[0]` | `x` | float32 | `[2, 64, 12, 12]` |
| `inputs[1]` | `conv_transpose.weight` | float32 | `[64, 128, 4, 4]` |
| `inputs[2]` | `conv_transpose.bias` | float32 | `[128]` |
| `output` | `output` | float32 | `[2, 128, 26, 26]` |

## CUDA implementation

Implement `void solve(const Tensor* inputs, Tensor output, cudaStream_t stream)` in `solution.cu`. Launch kernels on `stream` and leave all inputs unchanged. Shapes are per instance. For each instance `b`, read each tensor at offset `b * tensor.count` and write `output.count` elements at offset `b * output.count`. Process all `output.instances` instances independently.
