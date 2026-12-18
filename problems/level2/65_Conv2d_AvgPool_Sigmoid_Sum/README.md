# 2/65 Conv2d AvgPool Sigmoid Sum

## Formula and calculation

1. Apply NCHW cross-correlation using `conv.weight` with kernel 3×3, stride 1×1, padding 0×0 and dilation 1×1. Use 1 group. Add `conv.bias` per output channel.
2. Apply average pooling per sample and channel with kernel 4×4, stride 4×4, padding 0×0 and dilation 1×1.
3. Apply sigmoid and sum over all channels and spatial positions per sample.

```text
q = p + t
z[b,o,p] = conv.bias[o] + sum_(c,t) x[b,c,q] * conv.weight[o,c,t]
output = sum_channels_and_spatial(sigmoid(pool(z)))
```

**Operator formulas**

```text
pool(v)[p] = mean_t v[p * [4,4] + t]
sigmoid(v) = 1 / (1 + exp(-v))
```

- For sample `b`, output channel `o` and spatial position `p`, sum over input channels in the same group and all kernel positions `t`. Spatial arithmetic is componentwise. Skip out-of-range input coordinates `q`.
- For pooling, `p` is the output position and `t` ranges over the specified kernel offsets.
- Subscripts identify the reduction or normalization axes. Keep or remove singleton axes to match the output shape.

## Inputs and output

| Argument | Name | Type | Shape |
| --- | --- | --- | --- |
| `inputs[0]` | `x` | float32 | `[2, 8, 12, 12]` |
| `inputs[1]` | `conv.weight` | float32 | `[64, 8, 3, 3]` |
| `inputs[2]` | `conv.bias` | float32 | `[64]` |
| `output` | `output` | float32 | `[2]` |

## CUDA implementation

Implement `void solve(const Tensor* inputs, Tensor output, cudaStream_t stream)` in `solution.cu`. Launch kernels on `stream` and leave all inputs unchanged. Shapes are per instance. For each instance `b`, read each tensor at offset `b * tensor.count` and write `output.count` elements at offset `b * output.count`. Process all `output.instances` instances independently.
