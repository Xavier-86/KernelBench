# 2/11 ConvTranspose2d BatchNorm Tanh MaxPool GroupNorm

## Formula and calculation

1. Apply NCHW transposed convolution using `conv_transpose.weight` with kernel 5×5, stride 1×1, padding 1×1 and dilation 1×1. Use 1 group. Set output padding to 0×0. Add `conv_transpose.bias` per output channel.
2. Apply batch normalization and tanh.
3. Apply max pooling per sample and channel with kernel 2×2, stride 2×2, padding 0×0 and dilation 1×1.
4. Apply group normalization with 8 groups.

```text
q = p + [1,1] - t
z[b,o,p] = conv_transpose.bias[o] + sum_(c,t) x[b,c,q] * conv_transpose.weight[c,o,t]
a = pool(tanh(BN(z)))
output = GN(a, 8)
```

**Operator formulas**

```text
pool(v)[p] = max_t v[p * [2,2] + t]
normalize(v) = (v - mean(v)) / sqrt(mean((v - mean(v))^2) + 1e-5)
GN(v, G) = normalize(v) * group_norm.weight + group_norm.bias
BN(v) = (v - batch_norm.running_mean) / sqrt(batch_norm.running_var + 1e-5) * batch_norm.weight + batch_norm.bias
```

- For sample `b`, output channel `o` and spatial position `p`, sum over input channels in the same group and all kernel positions `t`. Spatial arithmetic is componentwise. Skip noninteger or out-of-range input coordinates `q`.
- For pooling, `p` is the output position and `t` ranges over the specified kernel offsets.
- For `GN`, split the channels or features into `G` equal contiguous groups per sample. Normalize each group including all spatial positions, then apply the affine parameters per channel or feature.
- Use the stored batch statistics per channel or feature. Ignore the batch counter.

## Inputs and output

| Argument | Name | Type | Shape |
| --- | --- | --- | --- |
| `inputs[0]` | `x` | float32 | `[2, 64, 12, 12]` |
| `inputs[1]` | `conv_transpose.weight` | float32 | `[64, 128, 5, 5]` |
| `inputs[2]` | `conv_transpose.bias` | float32 | `[128]` |
| `inputs[3]` | `batch_norm.weight` | float32 | `[128]` |
| `inputs[4]` | `batch_norm.bias` | float32 | `[128]` |
| `inputs[5]` | `batch_norm.running_mean` | float32 | `[128]` |
| `inputs[6]` | `batch_norm.running_var` | float32 | `[128]` |
| `inputs[7]` | `batch_norm.num_batches_tracked` | int64 | scalar |
| `inputs[8]` | `group_norm.weight` | float32 | `[128]` |
| `inputs[9]` | `group_norm.bias` | float32 | `[128]` |
| `output` | `output` | float32 | `[2, 128, 7, 7]` |

## CUDA implementation

Implement `void solve(const Tensor* inputs, Tensor output, cudaStream_t stream)` in `solution.cu`. Launch kernels on `stream` and leave all inputs unchanged. Shapes are per instance. For each instance `b`, read each tensor at offset `b * tensor.count` and write `output.count` elements at offset `b * output.count`. Process all `output.instances` instances independently.
