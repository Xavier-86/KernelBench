# 2/68 Matmul Min Subtract

## Formula and calculation

Compute `x @ linear.weightᵀ + linear.bias` for each row. For each linear result `z`, write `min(z, constant) - constant`.

```text
z = x @ linear.weight^T + linear.bias
output = min(z, constant) - constant
```

- Each linear layer computes `(x @ W^T)[b,j] = sum_k x[b,k] * W[j,k]`. Broadcast any layer bias across rows.

## Inputs and output

| Argument | Name | Type | Shape |
| --- | --- | --- | --- |
| `inputs[0]` | `x` | float32 | `[2, 128]` |
| `inputs[1]` | `constant` | float32 | scalar |
| `inputs[2]` | `linear.weight` | float32 | `[1024, 128]` |
| `inputs[3]` | `linear.bias` | float32 | `[1024]` |
| `output` | `output` | float32 | `[2, 1024]` |

## CUDA implementation

Implement `void solve(const Tensor* inputs, Tensor output, cudaStream_t stream)` in `solution.cu`. Launch kernels on `stream` and leave all inputs unchanged. Shapes are per instance. For each instance `b`, read each tensor at offset `b * tensor.count` and write `output.count` elements at offset `b * output.count`. Process all `output.instances` instances independently.
