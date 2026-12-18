# 2/44 ConvTranspose2d Multiply GlobalAvgPool GlobalAvgPool Mean

## Formula and calculation

1. Apply NCHW transposed convolution using `conv_transpose.weight` with kernel 3×3, stride 2×2, padding 1×1 and dilation 1×1. Use 1 group. Set output padding to 1×1. Add `conv_transpose.bias` per output channel.
2. Multiply by 0.5 and average over height and width per sample and channel. Averaging the remaining singleton spatial axes leaves these values unchanged.

```text
q = (p + [1,1] - t) / [2,2]
z[b,o,p] = conv_transpose.bias[o] + sum_(c,t) x[b,c,q] * conv_transpose.weight[c,o,t]
output = mean_spatial(0.5 * z)
```

- For sample `b`, output channel `o` and spatial position `p`, sum over input channels in the same group and all kernel positions `t`. Spatial arithmetic is componentwise. Skip noninteger or out-of-range input coordinates `q`.
- Subscripts identify the reduction or normalization axes. Keep or remove singleton axes to match the output shape.

## Inputs and output

| Argument | Name | Type | Shape |
| --- | --- | --- | --- |
| `inputs[0]` | `x` | float32 | `[2, 64, 12, 12]` |
| `inputs[1]` | `conv_transpose.weight` | float32 | `[64, 128, 3, 3]` |
| `inputs[2]` | `conv_transpose.bias` | float32 | `[128]` |
| `output` | `output` | float32 | `[2, 128, 1, 1]` |

## CUDA implementation

Implement `void solve(const Tensor* inputs, Tensor output, cudaStream_t stream)` in `solution.cu`. Launch kernels on `stream` and leave all inputs unchanged. Shapes are per instance. For each instance `b`, read each tensor at offset `b * tensor.count` and write `output.count` elements at offset `b * output.count`. Process all `output.instances` instances independently.
