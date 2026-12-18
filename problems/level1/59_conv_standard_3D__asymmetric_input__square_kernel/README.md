# 1/59 Standard 3D convolution

## Formula and calculation

Apply NCDHW cross-correlation using `conv3d.weight` with kernel 3×3×1, stride 1×1×1, padding 0×0×0 and dilation 1×1×1. Use 1 group.

For sample `b`, output channel `o` and spatial position `p`, sum over input channels in the same group and all kernel positions `t`. Spatial arithmetic is componentwise. Skip out-of-range input coordinates `q`.

```text
q = p + t
output[b,o,p] = sum_(c,t) x[b,c,q] * conv3d.weight[o,c,t]
```

## Inputs and output

| Argument | Name | Type | Shape |
| --- | --- | --- | --- |
| `inputs[0]` | `x` | float32 | `[2, 3, 24, 24, 10]` |
| `inputs[1]` | `conv3d.weight` | float32 | `[8, 3, 3, 3, 1]` |
| `output` | `output` | float32 | `[2, 8, 22, 22, 10]` |

## CUDA implementation

Implement `void solve(const Tensor* inputs, Tensor output, cudaStream_t stream)` in `solution.cu`. Launch kernels on `stream` and leave all inputs unchanged. Shapes are per instance. For each instance `b`, read each tensor at offset `b * tensor.count` and write `output.count` elements at offset `b * output.count`. Process all `output.instances` instances independently.
