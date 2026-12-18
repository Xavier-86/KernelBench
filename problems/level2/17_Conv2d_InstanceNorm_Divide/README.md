# 2/17 Conv2d InstanceNorm Divide

## Formula and calculation

1. Apply NCHW cross-correlation using `conv.weight` with kernel 3×3, stride 1×1, padding 0×0 and dilation 1×1. Use 1 group. Add `conv.bias` per output channel.
2. Apply instance normalization over height and width without an affine transform.
3. Divide by 2.

```text
q = p + t
z[b,o,p] = conv.bias[o] + sum_(c,t) x[b,c,q] * conv.weight[o,c,t]
output = normalize_spatial(z) / 2
```

**Operator formulas**

```text
normalize(v) = (v - mean(v)) / sqrt(mean((v - mean(v))^2) + 1e-5)
```

- For sample `b`, output channel `o` and spatial position `p`, sum over input channels in the same group and all kernel positions `t`. Spatial arithmetic is componentwise. Skip out-of-range input coordinates `q`.
- Subscripts identify the reduction or normalization axes. Keep or remove singleton axes to match the output shape.

## Inputs and output

| Argument | Name | Type | Shape |
| --- | --- | --- | --- |
| `inputs[0]` | `x` | float32 | `[2, 64, 12, 12]` |
| `inputs[1]` | `conv.weight` | float32 | `[128, 64, 3, 3]` |
| `inputs[2]` | `conv.bias` | float32 | `[128]` |
| `output` | `output` | float32 | `[2, 128, 10, 10]` |

## CUDA implementation

Implement `void solve(const Tensor* inputs, Tensor output, cudaStream_t stream)` in `solution.cu`. Launch kernels on `stream` and leave all inputs unchanged. Shapes are per instance. For each instance `b`, read each tensor at offset `b * tensor.count` and write `output.count` elements at offset `b * output.count`. Process all `output.instances` instances independently.
