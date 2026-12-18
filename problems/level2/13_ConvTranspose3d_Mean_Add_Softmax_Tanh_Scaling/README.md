# 2/13 ConvTranspose3d Mean Add Softmax Tanh Scaling

## Formula and calculation

1. Apply NCDHW transposed convolution using `conv_transpose.weight` with kernel 3×3×3, stride 1×1×1, padding 1×1×1 and dilation 1×1×1. Use 1 group. Set output padding to 0×0×0. Add `conv_transpose.bias` per output channel.
2. Average over depth, add `bias` per channel and apply softmax across channels at each remaining position.
3. Apply tanh and multiply by 2.

```text
q = p + [1,1,1] - t
z[b,o,p] = conv_transpose.bias[o] + sum_(c,t) x[b,c,q] * conv_transpose.weight[c,o,t]
a = mean_depth(z) + bias
output = 2 * tanh(softmax_channels(a))
```

**Operator formulas**

```text
softmax(v)[i] = exp(v[i] - m) / sum_j exp(v[j] - m), where m = max_j v[j]
```

- For sample `b`, output channel `o` and spatial position `p`, sum over input channels in the same group and all kernel positions `t`. Spatial arithmetic is componentwise. Skip noninteger or out-of-range input coordinates `q`.
- Subscripts identify the reduction or normalization axes. Keep or remove singleton axes to match the output shape.

## Inputs and output

| Argument | Name | Type | Shape |
| --- | --- | --- | --- |
| `inputs[0]` | `x` | float32 | `[2, 16, 12, 12, 12]` |
| `inputs[1]` | `bias` | float32 | `[1, 64, 1, 1, 1]` |
| `inputs[2]` | `conv_transpose.weight` | float32 | `[16, 64, 3, 3, 3]` |
| `inputs[3]` | `conv_transpose.bias` | float32 | `[64]` |
| `output` | `output` | float32 | `[2, 64, 1, 12, 12]` |

## CUDA implementation

Implement `void solve(const Tensor* inputs, Tensor output, cudaStream_t stream)` in `solution.cu`. Launch kernels on `stream` and leave all inputs unchanged. Shapes are per instance. For each instance `b`, read each tensor at offset `b * tensor.count` and write `output.count` elements at offset `b * output.count`. Process all `output.instances` instances independently.
