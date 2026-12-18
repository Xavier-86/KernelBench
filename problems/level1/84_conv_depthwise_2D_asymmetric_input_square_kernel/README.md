# 1/84 Depthwise 2D convolution

## Formula and calculation

Apply NCHW cross-correlation using `conv2d.weight` with kernel 3×3, stride 1×1, padding 0×0 and dilation 1×1. Use 8 groups.

For sample `b`, output channel `o` and spatial position `p`, sum over input channels in the same group and all kernel positions `t`. Spatial arithmetic is componentwise. Skip out-of-range input coordinates `q`. Each depthwise filter reads only its own input channel.

```text
q = p + t
output[b,o,p] = sum_t x[b,o,q] * conv2d.weight[o,0,t]
```

## Inputs and output

| Argument | Name | Type | Shape |
| --- | --- | --- | --- |
| `inputs[0]` | `x` | float32 | `[2, 8, 24, 24]` |
| `inputs[1]` | `conv2d.weight` | float32 | `[8, 1, 3, 3]` |
| `output` | `output` | float32 | `[2, 8, 22, 22]` |

## CUDA implementation

Implement `void solve(const Tensor* inputs, Tensor output, cudaStream_t stream)` in `solution.cu`. Launch kernels on `stream` and leave all inputs unchanged. Shapes are per instance. For each instance `b`, read each tensor at offset `b * tensor.count` and write `output.count` elements at offset `b * output.count`. Process all `output.instances` instances independently.
