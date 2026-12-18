# 2/43 Conv3d Max LogSumExp ReLU

## Formula and calculation

1. Apply NCDHW cross-correlation using `conv.weight` with kernel 3×3×3, stride 1×1×1, padding 1×1×1 and dilation 1×1×1. Use 1 group. Add `conv.bias` per output channel.
2. Apply max pooling per sample and channel with kernel 2×2×2, stride 2×2×2, padding 0×0×0 and dilation 1×1×1.
3. Compute log-sum-exp across channels at each spatial position and apply ReLU.

```text
q = p - [1,1,1] + t
z[b,o,p] = conv.bias[o] + sum_(c,t) x[b,c,q] * conv.weight[o,c,t]
output = ReLU(LSE_channels(pool(z)))
```

**Operator formulas**

```text
pool(v)[p] = max_t v[p * [2,2,2] + t]
ReLU(v) = max(0, v)
LSE(v) = m + log(sum_j exp(v[j] - m)), where m = max_j v[j]
```

- For sample `b`, output channel `o` and spatial position `p`, sum over input channels in the same group and all kernel positions `t`. Spatial arithmetic is componentwise. Skip out-of-range input coordinates `q`.
- For pooling, `p` is the output position and `t` ranges over the specified kernel offsets.
- Subscripts identify the reduction or normalization axes. Keep or remove singleton axes to match the output shape.

## Inputs and output

| Argument | Name | Type | Shape |
| --- | --- | --- | --- |
| `inputs[0]` | `x` | float32 | `[2, 32, 12, 12, 12]` |
| `inputs[1]` | `conv.weight` | float32 | `[64, 32, 3, 3, 3]` |
| `inputs[2]` | `conv.bias` | float32 | `[64]` |
| `output` | `output` | float32 | `[2, 1, 6, 6, 6]` |

## CUDA implementation

Implement `void solve(const Tensor* inputs, Tensor output, cudaStream_t stream)` in `solution.cu`. Launch kernels on `stream` and leave all inputs unchanged. Shapes are per instance. For each instance `b`, read each tensor at offset `b * tensor.count` and write `output.count` elements at offset `b * output.count`. Process all `output.instances` instances independently.
