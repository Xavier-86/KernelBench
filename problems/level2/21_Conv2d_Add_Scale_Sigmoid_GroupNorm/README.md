# 2/21 Conv2d Add Scale Sigmoid GroupNorm

## Formula and calculation

1. Apply NCHW cross-correlation using `conv.weight` with kernel 3×3, stride 1×1, padding 0×0 and dilation 1×1. Use 1 group. Add `conv.bias` per output channel.
2. Add `bias` and multiply by `scale` per channel.
3. Apply sigmoid followed by group normalization with 8 groups.

```text
q = p + t
z[b,o,p] = conv.bias[o] + sum_(c,t) x[b,c,q] * conv.weight[o,c,t]
a = sigmoid((z + bias) * scale)
output = GN(a, 8)
```

**Operator formulas**

```text
normalize(v) = (v - mean(v)) / sqrt(mean((v - mean(v))^2) + 1e-5)
GN(v, G) = normalize(v) * group_norm.weight + group_norm.bias
sigmoid(v) = 1 / (1 + exp(-v))
```

- For sample `b`, output channel `o` and spatial position `p`, sum over input channels in the same group and all kernel positions `t`. Spatial arithmetic is componentwise. Skip out-of-range input coordinates `q`.
- For `GN`, split the channels or features into `G` equal contiguous groups per sample. Normalize each group including all spatial positions, then apply the affine parameters per channel or feature.

## Inputs and output

| Argument | Name | Type | Shape |
| --- | --- | --- | --- |
| `inputs[0]` | `x` | float32 | `[2, 8, 12, 12]` |
| `inputs[1]` | `bias` | float32 | `[32, 1, 1]` |
| `inputs[2]` | `scale` | float32 | `[32, 1, 1]` |
| `inputs[3]` | `conv.weight` | float32 | `[32, 8, 3, 3]` |
| `inputs[4]` | `conv.bias` | float32 | `[32]` |
| `inputs[5]` | `group_norm.weight` | float32 | `[32]` |
| `inputs[6]` | `group_norm.bias` | float32 | `[32]` |
| `output` | `output` | float32 | `[2, 32, 10, 10]` |

## CUDA implementation

Implement `void solve(const Tensor* inputs, Tensor output, cudaStream_t stream)` in `solution.cu`. Launch kernels on `stream` and leave all inputs unchanged. Shapes are per instance. For each instance `b`, read each tensor at offset `b * tensor.count` and write `output.count` elements at offset `b * output.count`. Process all `output.instances` instances independently.
