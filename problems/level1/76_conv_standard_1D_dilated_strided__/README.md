# 1/76 Standard 1D convolution

## Formula and calculation

Apply NCW cross-correlation using `conv1d.weight` with kernel 3, stride 3, padding 0 and dilation 4. Use 1 group.

For sample `b`, output channel `o` and spatial position `p`, sum over input channels in the same group and all kernel positions `t`. Spatial arithmetic is componentwise. Skip out-of-range input coordinates `q`.

```text
q = p * 3 + t * 4
output[b,o,p] = sum_(c,t) x[b,c,q] * conv1d.weight[o,c,t]
```

## Inputs and output

| Argument | Name | Type | Shape |
| --- | --- | --- | --- |
| `inputs[0]` | `x` | float32 | `[2, 8, 257]` |
| `inputs[1]` | `conv1d.weight` | float32 | `[8, 8, 3]` |
| `output` | `output` | float32 | `[2, 8, 83]` |

## CUDA implementation

Implement `void solve(const Tensor* inputs, Tensor output, cudaStream_t stream)` in `solution.cu`. Launch kernels on `stream` and leave all inputs unchanged. Shapes are per instance. For each instance `b`, read each tensor at offset `b * tensor.count` and write `output.count` elements at offset `b * output.count`. Process all `output.instances` instances independently.
