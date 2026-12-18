# 2/83 Conv3d GroupNorm Min Clamp Dropout

## Formula and calculation

1. Apply NCDHW cross-correlation using `conv.weight` with kernel 3×3×3, stride 1×1×1, padding 0×0×0 and dilation 1×1×1. Use 1 group. Add `conv.bias` per output channel.
2. Apply group normalization with 8 groups, take the elementwise minimum with zero and clamp to `[0, 1]`. Dropout is disabled, so all finite results are zero.

```text
q = p + t
z[b,o,p] = conv.bias[o] + sum_(c,t) x[b,c,q] * conv.weight[o,c,t]
a = GN(z, 8)
output = clamp(min(a, 0), 0, 1)
```

**Operator formulas**

```text
normalize(v) = (v - mean(v)) / sqrt(mean((v - mean(v))^2) + 1e-5)
GN(v, G) = normalize(v) * norm.weight + norm.bias
clamp(v, lo, hi) = min(hi, max(lo, v))
```

- For sample `b`, output channel `o` and spatial position `p`, sum over input channels in the same group and all kernel positions `t`. Spatial arithmetic is componentwise. Skip out-of-range input coordinates `q`.
- For `GN`, split the channels or features into `G` equal contiguous groups per sample. Normalize each group including all spatial positions, then apply the affine parameters per channel or feature.

## Inputs and output

| Argument | Name | Type | Shape |
| --- | --- | --- | --- |
| `inputs[0]` | `x` | float32 | `[2, 3, 12, 12, 12]` |
| `inputs[1]` | `conv.weight` | float32 | `[16, 3, 3, 3, 3]` |
| `inputs[2]` | `conv.bias` | float32 | `[16]` |
| `inputs[3]` | `norm.weight` | float32 | `[16]` |
| `inputs[4]` | `norm.bias` | float32 | `[16]` |
| `output` | `output` | float32 | `[2, 16, 10, 10, 10]` |

## CUDA implementation

Implement `void solve(const Tensor* inputs, Tensor output, cudaStream_t stream)` in `solution.cu`. Launch kernels on `stream` and leave all inputs unchanged. Shapes are per instance. For each instance `b`, read each tensor at offset `b * tensor.count` and write `output.count` elements at offset `b * output.count`. Process all `output.instances` instances independently.
