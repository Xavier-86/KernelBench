# 2/40 Matmul Scaling ResidualAdd

## Formula and calculation

Compute `x @ matmul.weightᵀ + matmul.bias` for each row. For each linear result `z`, write `0.5 * z + z`.

```text
z = x @ matmul.weight^T + matmul.bias
output = 0.5 * z + z
```

- Each linear layer computes `(x @ W^T)[b,j] = sum_k x[b,k] * W[j,k]`. Broadcast any layer bias across rows.

## Inputs and output

| Argument | Name | Type | Shape |
| --- | --- | --- | --- |
| `inputs[0]` | `x` | float32 | `[2, 128]` |
| `inputs[1]` | `matmul.weight` | float32 | `[1024, 128]` |
| `inputs[2]` | `matmul.bias` | float32 | `[1024]` |
| `output` | `output` | float32 | `[2, 1024]` |

## CUDA implementation

Implement `void solve(const Tensor* inputs, Tensor output, cudaStream_t stream)` in `solution.cu`. Launch kernels on `stream` and leave all inputs unchanged. Shapes are per instance. For each instance `b`, read each tensor at offset `b * tensor.count` and write `output.count` elements at offset `b * output.count`. Process all `output.instances` instances independently.
