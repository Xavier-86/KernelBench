# 2/16 ConvTranspose2d Mish Add Hardtanh Scaling

Apply NCHW transposed convolution using `conv_transpose.weight` with kernel 3×3, stride 2×2, padding 1×1 and dilation 1×1. Use 1 group. Set output padding to 1×1. Add `conv_transpose.bias` per output channel. Apply Mish, add 0.5, clamp to `[-1, 1]` and multiply by 2.

Use `Mish(v) = v * tanh(log(1 + exp(v)))`.

## Inputs and output

| Argument | Name | Type | Shape |
| --- | --- | --- | --- |
| `inputs[0]` | `x` | float32 | `[2, 64, 12, 12]` |
| `inputs[1]` | `conv_transpose.weight` | float32 | `[64, 64, 3, 3]` |
| `inputs[2]` | `conv_transpose.bias` | float32 | `[64]` |
| `output` | `output` | float32 | `[2, 64, 24, 24]` |

## CUDA implementation

Implement `void solve(const Tensor* inputs, Tensor output, cudaStream_t stream)` in `solution.cu`. Launch kernels on `stream` and leave all inputs unchanged. Shapes are per instance. For each instance `b`, read each tensor at offset `b * tensor.count` and write `output.count` elements at offset `b * output.count`. Process all `output.instances` instances independently.
