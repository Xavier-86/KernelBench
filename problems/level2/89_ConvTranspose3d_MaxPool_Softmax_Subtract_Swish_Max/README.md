# 2/89 ConvTranspose3d MaxPool Softmax Subtract Swish Max

## Formula and calculation

1. Apply NCDHW transposed convolution using `conv_transpose.weight` with kernel 3×3×3, stride 2×2×2, padding 1×1×1 and dilation 1×1×1. Use 1 group. Set output padding to 1×1×1. Add `conv_transpose.bias` per output channel.
2. Apply max pooling per sample and channel with kernel 2×2×2, stride 2×2×2, padding 0×0×0 and dilation 1×1×1.
3. Apply softmax across channels, subtract `subtract` per channel and apply Swish.
4. Take the maximum across channels at each spatial position.

```text
q = (p + [1,1,1] - t) / [2,2,2]
z[b,o,p] = conv_transpose.bias[o] + sum_(c,t) x[b,c,q] * conv_transpose.weight[c,o,t]
a = softmax_channels(pool(z)) - subtract.reshape(1,16,1,1,1)
output = max_channels(Swish(a))
```

**Operator formulas**

```text
pool(v)[p] = max_t v[p * [2,2,2] + t]
Swish(v) = v * sigmoid(v)
sigmoid(v) = 1 / (1 + exp(-v))
softmax(v)[i] = exp(v[i] - m) / sum_j exp(v[j] - m), where m = max_j v[j]
```

- For sample `b`, output channel `o` and spatial position `p`, sum over input channels in the same group and all kernel positions `t`. Spatial arithmetic is componentwise. Skip noninteger or out-of-range input coordinates `q`.
- For pooling, `p` is the output position and `t` ranges over the specified kernel offsets.
- Subscripts identify the reduction or normalization axes. Keep or remove singleton axes to match the output shape.

## Inputs and output

| Argument | Name | Type | Shape |
| --- | --- | --- | --- |
| `inputs[0]` | `x` | float32 | `[2, 3, 12, 12, 12]` |
| `inputs[1]` | `subtract` | float32 | `[16]` |
| `inputs[2]` | `conv_transpose.weight` | float32 | `[3, 16, 3, 3, 3]` |
| `inputs[3]` | `conv_transpose.bias` | float32 | `[16]` |
| `output` | `output` | float32 | `[2, 12, 12, 12]` |

## CUDA implementation

Implement `void solve(const Tensor* inputs, Tensor output, cudaStream_t stream)` in `solution.cu`. Launch kernels on `stream` and leave all inputs unchanged. Shapes are per instance. For each instance `b`, read each tensor at offset `b * tensor.count` and write `output.count` elements at offset `b * output.count`. Process all `output.instances` instances independently.
