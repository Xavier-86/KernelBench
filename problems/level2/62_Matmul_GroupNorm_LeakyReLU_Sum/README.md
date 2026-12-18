# 2/62 Matmul GroupNorm LeakyReLU Sum

## Formula and calculation

Compute `x @ fc.weightᵀ + fc.bias` for each row. Apply group normalization with 512 groups and leaky ReLU with negative slope 0.01. Add each resulting element to itself.

```text
z = x @ fc.weight^T + fc.bias
a = LeakyReLU(GN(z, 512), 0.01)
output = a + a
```

**Operator formulas**

```text
normalize(v) = (v - mean(v)) / sqrt(mean((v - mean(v))^2) + 1e-5)
GN(v, G) = normalize(v) * gn.weight + gn.bias
LeakyReLU(v, a) = v if v >= 0, otherwise a * v
```

- Each linear layer computes `(x @ W^T)[b,j] = sum_k x[b,k] * W[j,k]`. Broadcast any layer bias across rows.
- For `GN`, split the channels or features into `G` equal contiguous groups per sample. Normalize each group including all spatial positions, then apply the affine parameters per channel or feature.

## Inputs and output

| Argument | Name | Type | Shape |
| --- | --- | --- | --- |
| `inputs[0]` | `x` | float32 | `[2, 128]` |
| `inputs[1]` | `fc.weight` | float32 | `[1024, 128]` |
| `inputs[2]` | `fc.bias` | float32 | `[1024]` |
| `inputs[3]` | `gn.weight` | float32 | `[1024]` |
| `inputs[4]` | `gn.bias` | float32 | `[1024]` |
| `output` | `output` | float32 | `[2, 1024]` |

## CUDA implementation

Implement `void solve(const Tensor* inputs, Tensor output, cudaStream_t stream)` in `solution.cu`. Launch kernels on `stream` and leave all inputs unchanged. Shapes are per instance. For each instance `b`, read each tensor at offset `b * tensor.count` and write `output.count` elements at offset `b * output.count`. Process all `output.instances` instances independently.
