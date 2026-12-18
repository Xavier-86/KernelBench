# 2/78 ConvTranspose3d Max Max Sum

Apply NCDHW transposed convolution using `conv_transpose.weight` with kernel 5×5×5, stride 2×2×2, padding 2×2×2 and dilation 1×1×1. Use 1 group. Set output padding to 0×0×0. Add `conv_transpose.bias` per output channel. Apply max pooling per sample and channel with kernel 2×2×2, stride 2×2×2, padding 0×0×0 and dilation 1×1×1. Apply max pooling per sample and channel with kernel 3×3×3, stride 3×3×3, padding 0×0×0 and dilation 1×1×1. Sum over channels at each remaining spatial position.

## Inputs and output

| Argument | Name | Type | Shape |
| --- | --- | --- | --- |
| `inputs[0]` | `x` | float32 | `[2, 32, 12, 12, 12]` |
| `inputs[1]` | `conv_transpose.weight` | float32 | `[32, 64, 5, 5, 5]` |
| `inputs[2]` | `conv_transpose.bias` | float32 | `[64]` |
| `output` | `output` | float32 | `[2, 1, 3, 3, 3]` |

## CUDA implementation

Implement `void solve(const Tensor* inputs, Tensor output, cudaStream_t stream)` in `solution.cu`. Launch kernels on `stream` and leave all inputs unchanged. Shapes are per instance. For each instance `b`, read each tensor at offset `b * tensor.count` and write `output.count` elements at offset `b * output.count`. Process all `output.instances` instances independently.
