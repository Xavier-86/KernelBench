# 2/45 Gemm Sigmoid LogSumExp

## Formula and calculation

Compute `h = sigmoid(x @ linear1.weightᵀ + linear1.bias)`. Compute `h @ linear2.weightᵀ + linear2.bias` and write the log-sum-exp of each row.

```text
h = sigmoid(x @ linear1.weight^T + linear1.bias)
z = h @ linear2.weight^T + linear2.bias
output = LSE_features(z)
```

**Operator formulas**

```text
sigmoid(v) = 1 / (1 + exp(-v))
LSE(v) = m + log(sum_j exp(v[j] - m)), where m = max_j v[j]
```

- Each linear layer computes `(x @ W^T)[b,j] = sum_k x[b,k] * W[j,k]`. Broadcast any layer bias across rows.
- Subscripts identify the reduction or normalization axes. Keep or remove singleton axes to match the output shape.

## Inputs and output

| Argument | Name | Type | Shape |
| --- | --- | --- | --- |
| `inputs[0]` | `x` | float32 | `[2, 128]` |
| `inputs[1]` | `linear1.weight` | float32 | `[128, 128]` |
| `inputs[2]` | `linear1.bias` | float32 | `[128]` |
| `inputs[3]` | `linear2.weight` | float32 | `[128, 128]` |
| `inputs[4]` | `linear2.bias` | float32 | `[128]` |
| `output` | `output` | float32 | `[2]` |

## CUDA implementation

Implement `void solve(const Tensor* inputs, Tensor output, cudaStream_t stream)` in `solution.cu`. Launch kernels on `stream` and leave all inputs unchanged. Shapes are per instance. For each instance `b`, read each tensor at offset `b * tensor.count` and write `output.count` elements at offset `b * output.count`. Process all `output.instances` instances independently.
