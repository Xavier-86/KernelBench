# 2/79 Conv3d Multiply InstanceNorm Clamp Multiply Max

## Formula and calculation

1. Apply NCDHW cross-correlation using `conv.weight` with kernel 3×3×3, stride 1×1×1, padding 0×0×0 and dilation 1×1×1. Use 1 group. Add `conv.bias` per output channel.
2. Multiply by `multiplier` per channel.
3. Apply instance normalization over all spatial axes without an affine transform.
4. Clamp to `[-1, 1]`, multiply by the same per-channel values and take the maximum across channels.

```text
q = p + t
z[b,o,p] = conv.bias[o] + sum_(c,t) x[b,c,q] * conv.weight[o,c,t]
a = normalize_spatial(z * multiplier)
output = max_channels(clamp(a, -1, 1) * multiplier)
```

**Operator formulas**

```text
normalize(v) = (v - mean(v)) / sqrt(mean((v - mean(v))^2) + 1e-5)
clamp(v, lo, hi) = min(hi, max(lo, v))
```

- For sample `b`, output channel `o` and spatial position `p`, sum over input channels in the same group and all kernel positions `t`. Spatial arithmetic is componentwise. Skip out-of-range input coordinates `q`.
- Subscripts identify the reduction or normalization axes. Keep or remove singleton axes to match the output shape.

## Inputs and output

| Argument | Name | Type | Shape |
| --- | --- | --- | --- |
| `inputs[0]` | `x` | float32 | `[2, 3, 12, 12, 12]` |
| `inputs[1]` | `multiplier` | float32 | `[16, 1, 1, 1]` |
| `inputs[2]` | `conv.weight` | float32 | `[16, 3, 3, 3, 3]` |
| `inputs[3]` | `conv.bias` | float32 | `[16]` |
| `output` | `output` | float32 | `[2, 10, 10, 10]` |

## CUDA implementation

Implement `void solve(const Tensor* inputs, Tensor output, cudaStream_t stream)` in `solution.cu`. Launch kernels on `stream` and leave all inputs unchanged. Shapes are per instance. For each instance `b`, read each tensor at offset `b * tensor.count` and write `output.count` elements at offset `b * output.count`. Process all `output.instances` instances independently.
