# 1/50 Standard 2D convolution

## Formula and calculation

Apply NCHW cross-correlation using `conv1.weight` with kernel 11×11, stride 4×4, padding 2×2 and dilation 1×1. Use 1 group. Add `conv1.bias` per output channel.

For sample `b`, output channel `o` and spatial position `p`, sum over input channels in the same group and all kernel positions `t`. Spatial arithmetic is componentwise. Skip out-of-range input coordinates `q`.

```text
q = p * [4,4] - [2,2] + t
output[b,o,p] = conv1.bias[o] + sum_(c,t) x[b,c,q] * conv1.weight[o,c,t]
```

## Inputs and output

| Argument | Name | Type | Shape |
| --- | --- | --- | --- |
| `inputs[0]` | `x` | float32 | `[2, 3, 224, 224]` |
| `inputs[1]` | `conv1.weight` | float32 | `[96, 3, 11, 11]` |
| `inputs[2]` | `conv1.bias` | float32 | `[96]` |
| `output` | `output` | float32 | `[2, 96, 55, 55]` |

## CUDA implementation

Implement `void solve(const Tensor* inputs, Tensor output, cudaStream_t stream)` in `solution.cu`. Launch kernels on `stream` and leave all inputs unchanged. Shapes are per instance. For each instance `b`, read each tensor at offset `b * tensor.count` and write `output.count` elements at offset `b * output.count`. Process all `output.instances` instances independently.
