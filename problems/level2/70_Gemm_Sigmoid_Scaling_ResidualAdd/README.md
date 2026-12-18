# 2/70 Gemm Sigmoid Scaling ResidualAdd

## Formula and calculation

Compute `x @ gemm.weightᵀ + gemm.bias` for each row. For each linear result `z`, write `2 * sigmoid(z) + z`.

```text
z = x @ gemm.weight^T + gemm.bias
output = 2 * sigmoid(z) + z
```

**Operator formulas**

```text
sigmoid(v) = 1 / (1 + exp(-v))
```

- Each linear layer computes `(x @ W^T)[b,j] = sum_k x[b,k] * W[j,k]`. Broadcast any layer bias across rows.

## Inputs and output

| Argument | Name | Type | Shape |
| --- | --- | --- | --- |
| `inputs[0]` | `x` | float32 | `[2, 128]` |
| `inputs[1]` | `gemm.weight` | float32 | `[128, 128]` |
| `inputs[2]` | `gemm.bias` | float32 | `[128]` |
| `output` | `output` | float32 | `[2, 128]` |

## CUDA implementation

Implement `void solve(const Tensor* inputs, Tensor output, cudaStream_t stream)` in `solution.cu`. Launch kernels on `stream` and leave all inputs unchanged. Shapes are per instance. For each instance `b`, read each tensor at offset `b * tensor.count` and write `output.count` elements at offset `b * output.count`. Process all `output.instances` instances independently.
