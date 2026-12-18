# 2/14 Gemm Divide Sum Scaling

## Formula and calculation

Compute `x @ weightᵀ` for each row. Divide by 2, sum each row and multiply each sum by 1.5.

```text
z = x @ weight^T
output = 1.5 * sum_features(z / 2)
```

- Each linear layer computes `(x @ W^T)[b,j] = sum_k x[b,k] * W[j,k]`. Broadcast any layer bias across rows.
- Subscripts identify the reduction or normalization axes. Keep or remove singleton axes to match the output shape.

## Inputs and output

| Argument | Name | Type | Shape |
| --- | --- | --- | --- |
| `inputs[0]` | `x` | float32 | `[2, 128]` |
| `inputs[1]` | `weight` | float32 | `[128, 128]` |
| `output` | `output` | float32 | `[2, 1]` |

## CUDA implementation

Implement `void solve(const Tensor* inputs, Tensor output, cudaStream_t stream)` in `solution.cu`. Launch kernels on `stream` and leave all inputs unchanged. Shapes are per instance. For each instance `b`, read each tensor at offset `b * tensor.count` and write `output.count` elements at offset `b * output.count`. Process all `output.instances` instances independently.
