# 2/26 ConvTranspose3d Add HardSwish

## Formula and calculation

1. Apply NCDHW transposed convolution using `conv_transpose.weight` with kernel 3×3×3, stride 2×2×2, padding 1×1×1 and dilation 1×1×1. Use 1 group. Set output padding to 1×1×1. Add `conv_transpose.bias` per output channel.
2. Add `add_input` elementwise to obtain `z`.
3. Write `z * HardSwish(z)`. The separate `bias` input is unused.

```text
q = (p + [1,1,1] - t) / [2,2,2]
z[b,o,p] = conv_transpose.bias[o] + sum_(c,t) x[b,c,q] * conv_transpose.weight[c,o,t]
a = z + add_input
output = a * HardSwish(a)
```

**Operator formulas**

```text
HardSwish(v) = v * clamp((v + 3) / 6, 0, 1)
clamp(v, lo, hi) = min(hi, max(lo, v))
```

- For sample `b`, output channel `o` and spatial position `p`, sum over input channels in the same group and all kernel positions `t`. Spatial arithmetic is componentwise. Skip noninteger or out-of-range input coordinates `q`.

## Inputs and output

| Argument | Name | Type | Shape |
| --- | --- | --- | --- |
| `inputs[0]` | `x` | float32 | `[2, 32, 12, 12, 12]` |
| `inputs[1]` | `add_input` | float32 | `[2, 64, 24, 24, 24]` |
| `inputs[2]` | `bias` | float32 | `[64, 1, 1, 1, 1]` |
| `inputs[3]` | `conv_transpose.weight` | float32 | `[32, 64, 3, 3, 3]` |
| `inputs[4]` | `conv_transpose.bias` | float32 | `[64]` |
| `output` | `output` | float32 | `[2, 64, 24, 24, 24]` |

## CUDA implementation

Implement `void solve(const Tensor* inputs, Tensor output, cudaStream_t stream)` in `solution.cu`. Launch kernels on `stream` and leave all inputs unchanged. Shapes are per instance. For each instance `b`, read each tensor at offset `b * tensor.count` and write `output.count` elements at offset `b * output.count`. Process all `output.instances` instances independently.
