# 2/93 ConvTranspose2d Add Min GELU Multiply

## Formula and calculation

1. Apply NCHW transposed convolution using `conv_transpose.weight` with kernel 4×4, stride 2×2, padding 0×0 and dilation 1×1. Use 1 group. Set output padding to 0×0. Add `conv_transpose.bias` per output channel.
2. Add 0.5, take the elementwise minimum with zero, apply GELU and multiply by 2.

```text
q = (p - t) / [2,2]
z[b,o,p] = conv_transpose.bias[o] + sum_(c,t) x[b,c,q] * conv_transpose.weight[c,o,t]
output = 2 * GELU(min(z + 0.5, 0))
```

**Operator formulas**

```text
GELU(v) = 0.5 * v * (1 + erf(v / sqrt(2)))
```

- For sample `b`, output channel `o` and spatial position `p`, sum over input channels in the same group and all kernel positions `t`. Spatial arithmetic is componentwise. Skip noninteger or out-of-range input coordinates `q`.

## Inputs and output

| Argument | Name | Type | Shape |
| --- | --- | --- | --- |
| `inputs[0]` | `x` | float32 | `[2, 64, 12, 12]` |
| `inputs[1]` | `conv_transpose.weight` | float32 | `[64, 128, 4, 4]` |
| `inputs[2]` | `conv_transpose.bias` | float32 | `[128]` |
| `output` | `output` | float32 | `[2, 128, 26, 26]` |

## CUDA implementation

Implement `void solve(const Tensor* inputs, Tensor output, cudaStream_t stream)` in `solution.cu`. Launch kernels on `stream` and leave all inputs unchanged. Shapes are per instance. For each instance `b`, read each tensor at offset `b * tensor.count` and write `output.count` elements at offset `b * output.count`. Process all `output.instances` instances independently.
