# 2/80 Gemm Max Subtract GELU

## Formula and calculation

Compute `x @ gemm.weightᵀ + gemm.bias` for each row. Take the maximum of each row. Subtract the mean of that single value from itself, then apply GELU. Each finite row produces zero.

```text
z = x @ gemm.weight^T + gemm.bias
m = max_features(z)
output = GELU(m - m)
```

**Operator formulas**

```text
GELU(v) = 0.5 * v * (1 + erf(v / sqrt(2)))
```

- Each linear layer computes `(x @ W^T)[b,j] = sum_k x[b,k] * W[j,k]`. Broadcast any layer bias across rows.
- Subscripts identify the reduction or normalization axes. Keep or remove singleton axes to match the output shape.

## Inputs and output

| Argument | Name | Type | Shape |
| --- | --- | --- | --- |
| `inputs[0]` | `x` | float32 | `[2, 128]` |
| `inputs[1]` | `gemm.weight` | float32 | `[1024, 128]` |
| `inputs[2]` | `gemm.bias` | float32 | `[1024]` |
| `output` | `output` | float32 | `[2, 1]` |

## CUDA implementation

Implement `void solve(const Tensor* inputs, Tensor output, cudaStream_t stream)` in `solution.cu`. Launch kernels on `stream` and leave all inputs unchanged. Shapes are per instance. For each instance `b`, read each tensor at offset `b * tensor.count` and write `output.count` elements at offset `b * output.count`. Process all `output.instances` instances independently.
