# 2/8 Conv3d Divide Max GlobalAvgPool BiasAdd Sum

## Formula and calculation

1. Apply NCDHW cross-correlation using `conv.weight` with kernel 3×3×3, stride 1×1×1, padding 0×0×0 and dilation 1×1×1. Use 1 group. Add `conv.bias` per output channel.
2. Divide by 2.
3. Apply max pooling per sample and channel with kernel 2×2×2, stride 2×2×2, padding 0×0×0 and dilation 1×1×1.
4. Average over all spatial axes, add `bias` per channel and sum across channels for each sample.

```text
q = p + t
z[b,o,p] = conv.bias[o] + sum_(c,t) x[b,c,q] * conv.weight[o,c,t]
a = mean_spatial(pool(z / 2))
output = sum_channels(a + bias)
```

**Operator formulas**

```text
pool(v)[p] = max_t v[p * [2,2,2] + t]
```

- For sample `b`, output channel `o` and spatial position `p`, sum over input channels in the same group and all kernel positions `t`. Spatial arithmetic is componentwise. Skip out-of-range input coordinates `q`.
- For pooling, `p` is the output position and `t` ranges over the specified kernel offsets.
- Subscripts identify the reduction or normalization axes. Keep or remove singleton axes to match the output shape.

## Inputs and output

| Argument | Name | Type | Shape |
| --- | --- | --- | --- |
| `inputs[0]` | `x` | float32 | `[2, 8, 12, 12, 12]` |
| `inputs[1]` | `bias` | float32 | `[16, 1, 1, 1]` |
| `inputs[2]` | `conv.weight` | float32 | `[16, 8, 3, 3, 3]` |
| `inputs[3]` | `conv.bias` | float32 | `[16]` |
| `output` | `output` | float32 | `[2, 1, 1, 1]` |

## CUDA implementation

Implement `void solve(const Tensor* inputs, Tensor output, cudaStream_t stream)` in `solution.cu`. Launch kernels on `stream` and leave all inputs unchanged. Shapes are per instance. For each instance `b`, read each tensor at offset `b * tensor.count` and write `output.count` elements at offset `b * output.count`. Process all `output.instances` instances independently.
