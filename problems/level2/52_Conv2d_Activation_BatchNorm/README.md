# 2/52 Conv2d Activation BatchNorm

## Formula and calculation

Apply NCHW cross-correlation using `conv.weight` with kernel 3×3, stride 1×1, padding 0×0 and dilation 1×1. Use 1 group. Add `conv.bias` per output channel. Apply Mish followed by batch normalization.

```text
q = p + t
z[b,o,p] = conv.bias[o] + sum_(c,t) x[b,c,q] * conv.weight[o,c,t]
output = BN(Mish(z))
```

**Operator formulas**

```text
BN(v) = (v - bn.running_mean) / sqrt(bn.running_var + 1e-5) * bn.weight + bn.bias
Mish(v) = v * tanh(log(1 + exp(v)))
```

- For sample `b`, output channel `o` and spatial position `p`, sum over input channels in the same group and all kernel positions `t`. Spatial arithmetic is componentwise. Skip out-of-range input coordinates `q`.
- Use the stored batch statistics per channel or feature. Ignore the batch counter.

## Inputs and output

| Argument | Name | Type | Shape |
| --- | --- | --- | --- |
| `inputs[0]` | `x` | float32 | `[2, 64, 12, 12]` |
| `inputs[1]` | `conv.weight` | float32 | `[128, 64, 3, 3]` |
| `inputs[2]` | `conv.bias` | float32 | `[128]` |
| `inputs[3]` | `bn.weight` | float32 | `[128]` |
| `inputs[4]` | `bn.bias` | float32 | `[128]` |
| `inputs[5]` | `bn.running_mean` | float32 | `[128]` |
| `inputs[6]` | `bn.running_var` | float32 | `[128]` |
| `inputs[7]` | `bn.num_batches_tracked` | int64 | scalar |
| `output` | `output` | float32 | `[2, 128, 10, 10]` |

## CUDA implementation

Implement `void solve(const Tensor* inputs, Tensor output, cudaStream_t stream)` in `solution.cu`. Launch kernels on `stream` and leave all inputs unchanged. Shapes are per instance. For each instance `b`, read each tensor at offset `b * tensor.count` and write `output.count` elements at offset `b * output.count`. Process all `output.instances` instances independently.
