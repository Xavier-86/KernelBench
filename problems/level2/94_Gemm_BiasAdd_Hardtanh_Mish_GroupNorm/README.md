# 2/94 Gemm BiasAdd Hardtanh Mish GroupNorm

## Formula and calculation

Compute `x @ gemm.weightᵀ + gemm.bias` for each row. Add `bias` per feature and clamp to `[-1, 1]`. Apply Mish and group normalization with 256 groups.

```text
z = x @ gemm.weight^T + gemm.bias
a = Mish(clamp(z + bias, -1, 1))
output = GN(a, 256)
```

**Operator formulas**

```text
normalize(v) = (v - mean(v)) / sqrt(mean((v - mean(v))^2) + 1e-5)
GN(v, G) = normalize(v) * groupnorm.weight + groupnorm.bias
Mish(v) = v * tanh(log(1 + exp(v)))
clamp(v, lo, hi) = min(hi, max(lo, v))
```

- Each linear layer computes `(x @ W^T)[b,j] = sum_k x[b,k] * W[j,k]`. Broadcast any layer bias across rows.
- For `GN`, split the channels or features into `G` equal contiguous groups per sample. Normalize each group including all spatial positions, then apply the affine parameters per channel or feature.

## Inputs and output

| Argument | Name | Type | Shape |
| --- | --- | --- | --- |
| `inputs[0]` | `x` | float32 | `[2, 128]` |
| `inputs[1]` | `bias` | float32 | `[1024]` |
| `inputs[2]` | `gemm.weight` | float32 | `[1024, 128]` |
| `inputs[3]` | `gemm.bias` | float32 | `[1024]` |
| `inputs[4]` | `groupnorm.weight` | float32 | `[1024]` |
| `inputs[5]` | `groupnorm.bias` | float32 | `[1024]` |
| `output` | `output` | float32 | `[2, 1024]` |

## CUDA implementation

Implement `void solve(const Tensor* inputs, Tensor output, cudaStream_t stream)` in `solution.cu`. Launch kernels on `stream` and leave all inputs unchanged. Shapes are per instance. For each instance `b`, read each tensor at offset `b * tensor.count` and write `output.count` elements at offset `b * output.count`. Process all `output.instances` instances independently.
