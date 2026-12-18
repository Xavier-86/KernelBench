# 2/27 Conv3d HardSwish GroupNorm Mean

## Formula and calculation

1. Apply NCDHW cross-correlation using `conv.weight` with kernel 4×4×4, stride 1×1×1, padding 0×0×0 and dilation 1×1×1. Use 1 group. Add `conv.bias` per output channel.
2. Apply HardSwish and group normalization with 4 groups.
3. Average over the spatial axes per sample and channel.

```text
q = p + t
z[b,o,p] = conv.bias[o] + sum_(c,t) x[b,c,q] * conv.weight[o,c,t]
output = mean_spatial(GN(HardSwish(z), 4))
```

**Operator formulas**

```text
normalize(v) = (v - mean(v)) / sqrt(mean((v - mean(v))^2) + 1e-5)
GN(v, G) = normalize(v) * group_norm.weight + group_norm.bias
HardSwish(v) = v * clamp((v + 3) / 6, 0, 1)
clamp(v, lo, hi) = min(hi, max(lo, v))
```

- For sample `b`, output channel `o` and spatial position `p`, sum over input channels in the same group and all kernel positions `t`. Spatial arithmetic is componentwise. Skip out-of-range input coordinates `q`.
- For `GN`, split the channels or features into `G` equal contiguous groups per sample. Normalize each group including all spatial positions, then apply the affine parameters per channel or feature.
- Subscripts identify the reduction or normalization axes. Keep or remove singleton axes to match the output shape.

## Inputs and output

| Argument | Name | Type | Shape |
| --- | --- | --- | --- |
| `inputs[0]` | `x` | float32 | `[2, 3, 12, 12, 12]` |
| `inputs[1]` | `conv.weight` | float32 | `[16, 3, 4, 4, 4]` |
| `inputs[2]` | `conv.bias` | float32 | `[16]` |
| `inputs[3]` | `group_norm.weight` | float32 | `[16]` |
| `inputs[4]` | `group_norm.bias` | float32 | `[16]` |
| `output` | `output` | float32 | `[2, 16]` |

## CUDA implementation

Implement `void solve(const Tensor* inputs, Tensor output, cudaStream_t stream)` in `solution.cu`. Launch kernels on `stream` and leave all inputs unchanged. Shapes are per instance. For each instance `b`, read each tensor at offset `b * tensor.count` and write `output.count` elements at offset `b * output.count`. Process all `output.instances` instances independently.
