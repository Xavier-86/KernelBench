# 2/88 Gemm GroupNorm Swish Multiply Swish

## Formula and calculation

Compute `x @ gemm.weightᵀ + gemm.bias` for each row. Apply group normalization with 256 groups and Swish. Multiply by `multiply_weight` per feature and apply Swish again.

```text
z = x @ gemm.weight^T + gemm.bias
a = Swish(GN(z, 256)) * multiply_weight
output = Swish(a)
```

**Operator formulas**

```text
normalize(v) = (v - mean(v)) / sqrt(mean((v - mean(v))^2) + 1e-5)
GN(v, G) = normalize(v) * group_norm.weight + group_norm.bias
Swish(v) = v * sigmoid(v)
sigmoid(v) = 1 / (1 + exp(-v))
```

- Each linear layer computes `(x @ W^T)[b,j] = sum_k x[b,k] * W[j,k]`. Broadcast any layer bias across rows.
- For `GN`, split the channels or features into `G` equal contiguous groups per sample. Normalize each group including all spatial positions, then apply the affine parameters per channel or feature.

## Inputs and output

| Argument | Name | Type | Shape |
| --- | --- | --- | --- |
| `inputs[0]` | `x` | float32 | `[2, 128]` |
| `inputs[1]` | `multiply_weight` | float32 | `[1024]` |
| `inputs[2]` | `gemm.weight` | float32 | `[1024, 128]` |
| `inputs[3]` | `gemm.bias` | float32 | `[1024]` |
| `inputs[4]` | `group_norm.weight` | float32 | `[1024]` |
| `inputs[5]` | `group_norm.bias` | float32 | `[1024]` |
| `output` | `output` | float32 | `[2, 1024]` |

## CUDA implementation

Implement `void solve(const Tensor* inputs, Tensor output, cudaStream_t stream)` in `solution.cu`. Launch kernels on `stream` and leave all inputs unchanged. Shapes are per instance. For each instance `b`, read each tensor at offset `b * tensor.count` and write `output.count` elements at offset `b * output.count`. Process all `output.instances` instances independently.
