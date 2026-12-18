# 2/60 ConvTranspose3d Swish GroupNorm HardSwish

## Formula and calculation

1. Apply NCDHW transposed convolution using `conv_transpose.weight` with kernel 3×3×3, stride 2×2×2, padding 1×1×1 and dilation 1×1×1. Use 1 group. Set output padding to 0×0×0. Add `conv_transpose.bias` per output channel.
2. Apply Swish, group normalization with 4 groups and HardSwish in order.

```text
q = (p + [1,1,1] - t) / [2,2,2]
z[b,o,p] = conv_transpose.bias[o] + sum_(c,t) x[b,c,q] * conv_transpose.weight[c,o,t]
a = GN(Swish(z), 4)
output = HardSwish(a)
```

**Operator formulas**

```text
normalize(v) = (v - mean(v)) / sqrt(mean((v - mean(v))^2) + 1e-5)
GN(v, G) = normalize(v) * group_norm.weight + group_norm.bias
Swish(v) = v * sigmoid(v)
HardSwish(v) = v * clamp((v + 3) / 6, 0, 1)
sigmoid(v) = 1 / (1 + exp(-v))
clamp(v, lo, hi) = min(hi, max(lo, v))
```

- For sample `b`, output channel `o` and spatial position `p`, sum over input channels in the same group and all kernel positions `t`. Spatial arithmetic is componentwise. Skip noninteger or out-of-range input coordinates `q`.
- For `GN`, split the channels or features into `G` equal contiguous groups per sample. Normalize each group including all spatial positions, then apply the affine parameters per channel or feature.

## Inputs and output

| Argument | Name | Type | Shape |
| --- | --- | --- | --- |
| `inputs[0]` | `x` | float32 | `[2, 3, 12, 12, 12]` |
| `inputs[1]` | `conv_transpose.weight` | float32 | `[3, 16, 3, 3, 3]` |
| `inputs[2]` | `conv_transpose.bias` | float32 | `[16]` |
| `inputs[3]` | `group_norm.weight` | float32 | `[16]` |
| `inputs[4]` | `group_norm.bias` | float32 | `[16]` |
| `output` | `output` | float32 | `[2, 16, 23, 23, 23]` |

## CUDA implementation

Implement `void solve(const Tensor* inputs, Tensor output, cudaStream_t stream)` in `solution.cu`. Launch kernels on `stream` and leave all inputs unchanged. Shapes are per instance. For each instance `b`, read each tensor at offset `b * tensor.count` and write `output.count` elements at offset `b * output.count`. Process all `output.instances` instances independently.
