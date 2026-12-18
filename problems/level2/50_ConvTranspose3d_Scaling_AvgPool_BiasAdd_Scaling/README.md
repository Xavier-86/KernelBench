# 2/50 ConvTranspose3d Scaling AvgPool BiasAdd Scaling

Apply NCDHW transposed convolution using `conv_transpose.weight` with kernel 3×3×3, stride 2×2×2, padding 1×1×1 and dilation 1×1×1. Use 1 group. Set output padding to 0×0×0. Add `conv_transpose.bias` per output channel. Multiply by the scalar `scale1`. Apply average pooling per sample and channel with kernel 2×2×2, stride 2×2×2, padding 0×0×0 and dilation 1×1×1. Add `bias` per channel and multiply by the scalar `scale2`.

## Inputs and output

| Argument | Name | Type | Shape |
| --- | --- | --- | --- |
| `inputs[0]` | `x` | float32 | `[2, 3, 12, 12, 12]` |
| `inputs[1]` | `scale1` | float32 | scalar |
| `inputs[2]` | `bias` | float32 | `[16, 1, 1, 1]` |
| `inputs[3]` | `scale2` | float32 | scalar |
| `inputs[4]` | `conv_transpose.weight` | float32 | `[3, 16, 3, 3, 3]` |
| `inputs[5]` | `conv_transpose.bias` | float32 | `[16]` |
| `output` | `output` | float32 | `[2, 16, 11, 11, 11]` |

## CUDA implementation

Implement `void solve(const Tensor* inputs, Tensor output, cudaStream_t stream)` in `solution.cu`. Launch kernels on `stream` and leave all inputs unchanged. Shapes are per instance. For each instance `b`, read each tensor at offset `b * tensor.count` and write `output.count` elements at offset `b * output.count`. Process all `output.instances` instances independently.
