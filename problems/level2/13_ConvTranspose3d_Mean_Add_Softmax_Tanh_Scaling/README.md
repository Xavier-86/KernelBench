# 2/13 ConvTranspose3d Mean Add Softmax Tanh Scaling

Apply NCDHW transposed convolution using `conv_transpose.weight` with kernel 3×3×3, stride 1×1×1, padding 1×1×1 and dilation 1×1×1. Use 1 group. Set output padding to 0×0×0. Add `conv_transpose.bias` per output channel. Average over depth, add `bias` per channel and apply softmax across channels at each remaining position. Apply tanh and multiply by 2.

## Inputs and output

| Argument | Name | Type | Shape |
| --- | --- | --- | --- |
| `inputs[0]` | `x` | float32 | `[2, 16, 12, 12, 12]` |
| `inputs[1]` | `bias` | float32 | `[1, 64, 1, 1, 1]` |
| `inputs[2]` | `conv_transpose.weight` | float32 | `[16, 64, 3, 3, 3]` |
| `inputs[3]` | `conv_transpose.bias` | float32 | `[64]` |
| `output` | `output` | float32 | `[2, 64, 1, 12, 12]` |

## CUDA implementation

Implement `void solve(const Tensor* inputs, Tensor output, cudaStream_t stream)` in `solution.cu`. Launch kernels on `stream` and leave all inputs unchanged. Shapes are per instance. For each instance `b`, read each tensor at offset `b * tensor.count` and write `output.count` elements at offset `b * output.count`. Process all `output.instances` instances independently.
