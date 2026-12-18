# 1/72 Transposed 3D convolution

## Formula and calculation

Apply NCDHW transposed convolution using `conv_transpose3d.weight` with kernel 3×5×7, stride 2×2×2, padding 1×2×3 and dilation 1×1×1. Use 4 groups. Set output padding to 1×1×1.

For sample `b`, output channel `o` and spatial position `p`, sum over input channels in the same group and all kernel positions `t`. Spatial arithmetic is componentwise. Skip noninteger or out-of-range input coordinates `q`. Local channel indices `j` start at zero within each group.

```text
group = floor(o / 2)
c = group * 2 + j
q = (p + [1,2,3] - t) / [2,2,2]
output[b,o,p] = sum_(j,t) x[b,c,q] * conv_transpose3d.weight[c, o % 2, t]
```

## Inputs and output

| Argument | Name | Type | Shape |
| --- | --- | --- | --- |
| `inputs[0]` | `x` | float32 | `[2, 8, 12, 24, 24]` |
| `inputs[1]` | `conv_transpose3d.weight` | float32 | `[8, 2, 3, 5, 7]` |
| `output` | `output` | float32 | `[2, 8, 24, 48, 48]` |

## CUDA implementation

Implement `void solve(const Tensor* inputs, Tensor output, cudaStream_t stream)` in `solution.cu`. Launch kernels on `stream` and leave all inputs unchanged. Shapes are per instance. For each instance `b`, read each tensor at offset `b * tensor.count` and write `output.count` elements at offset `b * output.count`. Process all `output.instances` instances independently.
