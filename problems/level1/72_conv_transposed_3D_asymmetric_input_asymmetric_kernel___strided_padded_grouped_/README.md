# 1/72 Transposed 3D convolution

Apply NCDHW transposed convolution using `conv_transpose3d.weight` with kernel 3×5×7, stride 2×2×2, padding 1×2×3 and dilation 1×1×1. Use 4 groups. Set output padding to 1×1×1.

## Inputs and output

| Argument | Name | Type | Shape |
| --- | --- | --- | --- |
| `inputs[0]` | `x` | float32 | `[2, 8, 12, 24, 24]` |
| `inputs[1]` | `conv_transpose3d.weight` | float32 | `[8, 2, 3, 5, 7]` |
| `output` | `output` | float32 | `[2, 8, 24, 48, 48]` |

## CUDA implementation

Implement `void solve(const Tensor* inputs, Tensor output, cudaStream_t stream)` in `solution.cu`. Launch kernels on `stream` and leave all inputs unchanged. Shapes are per instance. For each instance `b`, read each tensor at offset `b * tensor.count` and write `output.count` elements at offset `b * output.count`. Process all `output.instances` instances independently.
