# 1/80 Standard 2D convolution

## Formula and calculation

Apply NCHW cross-correlation using `conv2d.weight` with kernel 5×9, stride 1×1, padding 2×4 and dilation 2×3. Use 1 group.

For sample `b`, output channel `o` and spatial position `p`, sum over input channels in the same group and all kernel positions `t`. Spatial arithmetic is componentwise. Skip out-of-range input coordinates `q`.

```text
q = p - [2,4] + t * [2,3]
output[b,o,p] = sum_(c,t) x[b,c,q] * conv2d.weight[o,c,t]
```

## Inputs and output

| Argument | Name | Type | Shape |
| --- | --- | --- | --- |
| `inputs[0]` | `x` | float32 | `[2, 8, 24, 24]` |
| `inputs[1]` | `conv2d.weight` | float32 | `[8, 8, 5, 9]` |
| `output` | `output` | float32 | `[2, 8, 20, 8]` |

## CUDA implementation

Implement `void solve(const Tensor* inputs, Tensor output, cudaStream_t stream)` in `solution.cu`. Launch kernels on `stream` and leave all inputs unchanged. Shapes are per instance. For each instance `b`, read each tensor at offset `b * tensor.count` and write `output.count` elements at offset `b * output.count`. Process all `output.instances` instances independently.
