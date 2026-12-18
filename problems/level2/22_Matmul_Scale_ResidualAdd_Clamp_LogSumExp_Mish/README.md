# 2/22 Matmul Scale ResidualAdd Clamp LogSumExp Mish

## Formula and calculation

Compute `x @ matmul.weightᵀ + matmul.bias` for each row. Double the result and add it to itself. Clamp to `[-10, 10]` and compute the log-sum-exp of each row. For each such value `s`, write `s * Mish(s)`.

```text
z = x @ matmul.weight^T + matmul.bias
a = 2 * z
s = LSE_features(clamp(a + a, -10, 10))
output = s * Mish(s)
```

**Operator formulas**

```text
Mish(v) = v * tanh(log(1 + exp(v)))
clamp(v, lo, hi) = min(hi, max(lo, v))
LSE(v) = m + log(sum_j exp(v[j] - m)), where m = max_j v[j]
```

- Each linear layer computes `(x @ W^T)[b,j] = sum_k x[b,k] * W[j,k]`. Broadcast any layer bias across rows.
- Subscripts identify the reduction or normalization axes. Keep or remove singleton axes to match the output shape.

## Inputs and output

| Argument | Name | Type | Shape |
| --- | --- | --- | --- |
| `inputs[0]` | `x` | float32 | `[2, 128]` |
| `inputs[1]` | `matmul.weight` | float32 | `[128, 128]` |
| `inputs[2]` | `matmul.bias` | float32 | `[128]` |
| `output` | `output` | float32 | `[2, 1]` |

## CUDA implementation

Implement `void solve(const Tensor* inputs, Tensor output, cudaStream_t stream)` in `solution.cu`. Launch kernels on `stream` and leave all inputs unchanged. Shapes are per instance. For each instance `b`, read each tensor at offset `b * tensor.count` and write `output.count` elements at offset `b * output.count`. Process all `output.instances` instances independently.
