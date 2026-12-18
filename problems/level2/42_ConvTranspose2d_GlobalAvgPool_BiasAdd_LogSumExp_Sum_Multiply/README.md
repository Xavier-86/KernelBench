# 2/42 ConvTranspose2d GlobalAvgPool BiasAdd LogSumExp Sum Multiply

## Formula and calculation

1. Apply NCHW transposed convolution using `conv_transpose.weight` with kernel 3×3, stride 1×1, padding 0×0 and dilation 1×1. Use 1 group. Set output padding to 0×0. Add `conv_transpose.bias` per output channel.
2. Average over height and width, then add `bias` per channel.
3. Compute log-sum-exp across channels, sum over the resulting singleton axis and multiply by 10.

```text
q = p - t
z[b,o,p] = conv_transpose.bias[o] + sum_(c,t) x[b,c,q] * conv_transpose.weight[c,o,t]
a = mean_spatial(z) + bias
output = 10 * LSE_channels(a)
```

**Operator formulas**

```text
LSE(v) = m + log(sum_j exp(v[j] - m)), where m = max_j v[j]
```

- For sample `b`, output channel `o` and spatial position `p`, sum over input channels in the same group and all kernel positions `t`. Spatial arithmetic is componentwise. Skip noninteger or out-of-range input coordinates `q`.
- Subscripts identify the reduction or normalization axes. Keep or remove singleton axes to match the output shape.

## Inputs and output

| Argument | Name | Type | Shape |
| --- | --- | --- | --- |
| `inputs[0]` | `x` | float32 | `[2, 64, 12, 12]` |
| `inputs[1]` | `bias` | float32 | `[128, 1, 1]` |
| `inputs[2]` | `conv_transpose.weight` | float32 | `[64, 128, 3, 3]` |
| `inputs[3]` | `conv_transpose.bias` | float32 | `[128]` |
| `output` | `output` | float32 | `[2, 1]` |

## CUDA implementation

Implement `void solve(const Tensor* inputs, Tensor output, cudaStream_t stream)` in `solution.cu`. Launch kernels on `stream` and leave all inputs unchanged. Shapes are per instance. For each instance `b`, read each tensor at offset `b * tensor.count` and write `output.count` elements at offset `b * output.count`. Process all `output.instances` instances independently.
