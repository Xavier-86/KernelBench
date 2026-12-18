# 2/3 ConvTranspose3d Sum LayerNorm AvgPool GELU

## Formula and calculation

1. Apply NCDHW transposed convolution using `conv_transpose.weight` with kernel 3×3×3, stride 2×2×2, padding 1×1×1 and dilation 1×1×1. Use 1 group. Set output padding to 1×1×1. Add `conv_transpose.bias` per output channel.
2. Add the scalar `sum_weight`.
3. Apply layer normalization across the last 64 entries with `norm.weight` and `norm.bias`.
4. Apply average pooling per sample and channel with kernel 2×2×2, stride 2×2×2, padding 0×0×0 and dilation 1×1×1.
5. Apply GELU.

```text
q = (p + [1,1,1] - t) / [2,2,2]
z[b,o,p] = conv_transpose.bias[o] + sum_(c,t) x[b,c,q] * conv_transpose.weight[c,o,t]
a = LN(z + sum_weight)
output = GELU(pool(a))
```

**Operator formulas**

```text
pool(v)[p] = mean_t v[p * [2,2,2] + t]
normalize(v) = (v - mean(v)) / sqrt(mean((v - mean(v))^2) + 1e-5)
LN(v) = normalize(v) * norm.weight + norm.bias
GELU(v) = 0.5 * v * (1 + erf(v / sqrt(2)))
```

- For sample `b`, output channel `o` and spatial position `p`, sum over input channels in the same group and all kernel positions `t`. Spatial arithmetic is componentwise. Skip noninteger or out-of-range input coordinates `q`.
- For pooling, `p` is the output position and `t` ranges over the specified kernel offsets.
- For `LN`, normalize along the last axis, then apply the affine parameters on that axis.

## Inputs and output

| Argument | Name | Type | Shape |
| --- | --- | --- | --- |
| `inputs[0]` | `x` | float32 | `[2, 32, 12, 12, 32]` |
| `inputs[1]` | `sum_weight` | float32 | scalar |
| `inputs[2]` | `conv_transpose.weight` | float32 | `[32, 64, 3, 3, 3]` |
| `inputs[3]` | `conv_transpose.bias` | float32 | `[64]` |
| `inputs[4]` | `norm.weight` | float32 | `[64]` |
| `inputs[5]` | `norm.bias` | float32 | `[64]` |
| `output` | `output` | float32 | `[2, 64, 12, 12, 32]` |

## CUDA implementation

Implement `void solve(const Tensor* inputs, Tensor output, cudaStream_t stream)` in `solution.cu`. Launch kernels on `stream` and leave all inputs unchanged. Shapes are per instance. For each instance `b`, read each tensor at offset `b * tensor.count` and write `output.count` elements at offset `b * output.count`. Process all `output.instances` instances independently.
