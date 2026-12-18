# 1/75 Transposed 2D convolution

## Formula and calculation

Apply NCHW transposed convolution using `conv_transpose2d.weight` with kernel 3×5, stride 2×3, padding 1×2 and dilation 2×1. Use 4 groups. Set output padding to 0×0.

For sample `b`, output channel `o` and spatial position `p`, sum over input channels in the same group and all kernel positions `t`. Spatial arithmetic is componentwise. Skip noninteger or out-of-range input coordinates `q`. Local channel indices `j` start at zero within each group.

```text
group = floor(o / 2)
c = group * 2 + j
q = (p + [1,2] - t * [2,1]) / [2,3]
output[b,o,p] = sum_(j,t) x[b,c,q] * conv_transpose2d.weight[c, o % 2, t]
```

## Inputs and output

| Argument | Name | Type | Shape |
| --- | --- | --- | --- |
| `inputs[0]` | `x` | float32 | `[2, 8, 24, 24]` |
| `inputs[1]` | `conv_transpose2d.weight` | float32 | `[8, 2, 3, 5]` |
| `output` | `output` | float32 | `[2, 8, 49, 70]` |

## CUDA implementation

Implement `void solve(const Tensor* inputs, Tensor output, cudaStream_t stream)` in `solution.cu`. Launch kernels on `stream` and leave all inputs unchanged. Shapes are per instance. For each instance `b`, read each tensor at offset `b * tensor.count` and write `output.count` elements at offset `b * output.count`. Process all `output.instances` instances independently.
