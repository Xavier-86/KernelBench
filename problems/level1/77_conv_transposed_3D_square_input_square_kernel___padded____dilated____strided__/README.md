# 1/77 Transposed 3D convolution

## Formula and calculation

Apply NCDHW transposed convolution using `conv_transpose3d.weight` with kernel 3×3×3, stride 2×2×2, padding 1×1×1 and dilation 2×2×2. Use 1 group. Set output padding to 0×0×0.

For sample `b`, output channel `o` and spatial position `p`, sum over input channels in the same group and all kernel positions `t`. Spatial arithmetic is componentwise. Skip noninteger or out-of-range input coordinates `q`.

```text
q = (p + [1,1,1] - t * [2,2,2]) / [2,2,2]
output[b,o,p] = sum_(c,t) x[b,c,q] * conv_transpose3d.weight[c,o,t]
```

## Inputs and output

| Argument | Name | Type | Shape |
| --- | --- | --- | --- |
| `inputs[0]` | `x` | float32 | `[2, 8, 16, 24, 24]` |
| `inputs[1]` | `conv_transpose3d.weight` | float32 | `[8, 8, 3, 3, 3]` |
| `output` | `output` | float32 | `[2, 8, 33, 49, 49]` |

## CUDA implementation

Implement `void solve(const Tensor* inputs, Tensor output, cudaStream_t stream)` in `solution.cu`. Launch kernels on `stream` and leave all inputs unchanged. Shapes are per instance. For each instance `b`, read each tensor at offset `b * tensor.count` and write `output.count` elements at offset `b * output.count`. Process all `output.instances` instances independently.
