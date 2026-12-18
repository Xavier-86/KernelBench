# 2/7 Conv3d ReLU LeakyReLU GELU Sigmoid BiasAdd

## Formula and calculation

1. Apply NCDHW cross-correlation using `conv.weight` with kernel 3×3×3, stride 1×1×1, padding 0×0×0 and dilation 1×1×1. Use 1 group. Add `conv.bias` per output channel.
2. Apply ReLU, leaky ReLU with negative slope 0.01, GELU and sigmoid in order.
3. Add `bias` per channel.

```text
q = p + t
z[b,o,p] = conv.bias[o] + sum_(c,t) x[b,c,q] * conv.weight[o,c,t]
a = LeakyReLU(ReLU(z), 0.01)
output = sigmoid(GELU(a)) + bias
```

**Operator formulas**

```text
ReLU(v) = max(0, v)
LeakyReLU(v, a) = v if v >= 0, otherwise a * v
GELU(v) = 0.5 * v * (1 + erf(v / sqrt(2)))
sigmoid(v) = 1 / (1 + exp(-v))
```

- For sample `b`, output channel `o` and spatial position `p`, sum over input channels in the same group and all kernel positions `t`. Spatial arithmetic is componentwise. Skip out-of-range input coordinates `q`.

## Inputs and output

| Argument | Name | Type | Shape |
| --- | --- | --- | --- |
| `inputs[0]` | `x` | float32 | `[2, 8, 12, 12, 12]` |
| `inputs[1]` | `bias` | float32 | `[32, 1, 1, 1]` |
| `inputs[2]` | `conv.weight` | float32 | `[32, 8, 3, 3, 3]` |
| `inputs[3]` | `conv.bias` | float32 | `[32]` |
| `output` | `output` | float32 | `[2, 32, 10, 10, 10]` |

## CUDA implementation

Implement `void solve(const Tensor* inputs, Tensor output, cudaStream_t stream)` in `solution.cu`. Launch kernels on `stream` and leave all inputs unchanged. Shapes are per instance. For each instance `b`, read each tensor at offset `b * tensor.count` and write `output.count` elements at offset `b * output.count`. Process all `output.instances` instances independently.
