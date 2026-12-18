# 2/74 ConvTranspose3d LeakyReLU Multiply LeakyReLU Max

## Formula and calculation

1. Apply NCDHW transposed convolution using `conv_transpose.weight` with kernel 3×3×3, stride 2×2×2, padding 1×1×1 and dilation 1×1×1. Use 1 group. Set output padding to 1×1×1. Add `conv_transpose.bias` per output channel.
2. Apply leaky ReLU, multiply by `multiplier` per channel and apply leaky ReLU again.
3. Use a negative slope of 0.2 both times.
4. Apply max pooling per sample and channel with kernel 2×2×2, stride 2×2×2, padding 0×0×0 and dilation 1×1×1.

```text
q = (p + [1,1,1] - t) / [2,2,2]
z[b,o,p] = conv_transpose.bias[o] + sum_(c,t) x[b,c,q] * conv_transpose.weight[c,o,t]
a = LeakyReLU(z, 0.2) * multiplier
output = pool(LeakyReLU(a, 0.2))
```

**Operator formulas**

```text
pool(v)[p] = max_t v[p * [2,2,2] + t]
LeakyReLU(v, a) = v if v >= 0, otherwise a * v
```

- For sample `b`, output channel `o` and spatial position `p`, sum over input channels in the same group and all kernel positions `t`. Spatial arithmetic is componentwise. Skip noninteger or out-of-range input coordinates `q`.
- For pooling, `p` is the output position and `t` ranges over the specified kernel offsets.

## Inputs and output

| Argument | Name | Type | Shape |
| --- | --- | --- | --- |
| `inputs[0]` | `x` | float32 | `[2, 16, 12, 12, 12]` |
| `inputs[1]` | `multiplier` | float32 | `[32, 1, 1, 1]` |
| `inputs[2]` | `conv_transpose.weight` | float32 | `[16, 32, 3, 3, 3]` |
| `inputs[3]` | `conv_transpose.bias` | float32 | `[32]` |
| `output` | `output` | float32 | `[2, 32, 12, 12, 12]` |

## CUDA implementation

Implement `void solve(const Tensor* inputs, Tensor output, cudaStream_t stream)` in `solution.cu`. Launch kernels on `stream` and leave all inputs unchanged. Shapes are per instance. For each instance `b`, read each tensor at offset `b * tensor.count` and write `output.count` elements at offset `b * output.count`. Process all `output.instances` instances independently.
