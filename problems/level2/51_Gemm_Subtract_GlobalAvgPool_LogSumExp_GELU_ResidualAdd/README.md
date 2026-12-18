# 2/51 Gemm Subtract GlobalAvgPool LogSumExp GELU ResidualAdd

## Formula and calculation

1. Compute `x @ gemm.weightᵀ + gemm.bias` for each row.
2. Subtract `subtract` per feature and average each row. Log-sum-exp over the single remaining feature preserves this mean.
3. Apply GELU and add the resulting scalar to every entry of the corresponding original row of `x`.

```text
z = x @ gemm.weight^T + gemm.bias
m = mean_features(z - subtract)
output = x + GELU(m)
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
| `inputs[1]` | `subtract` | float32 | `[1024]` |
| `inputs[2]` | `gemm.weight` | float32 | `[1024, 128]` |
| `inputs[3]` | `gemm.bias` | float32 | `[1024]` |
| `output` | `output` | float32 | `[2, 128]` |

## CUDA implementation

Implement `void solve(const Tensor* inputs, Tensor output, cudaStream_t stream)` in `solution.cu`. Launch kernels on `stream` and leave all inputs unchanged. Shapes are per instance. For each instance `b`, read each tensor at offset `b * tensor.count` and write `output.count` elements at offset `b * output.count`. Process all `output.instances` instances independently.
