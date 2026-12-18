# 2/95 Matmul Add Swish Tanh GELU Hardtanh

## Formula and calculation

Compute `x @ matmul.weightᵀ + matmul.bias` for each row. Add `add_value` per feature, then apply Swish, tanh and GELU in order. Clamp to `[-1, 1]`.

```text
z = x @ matmul.weight^T + matmul.bias
a = Swish(z + add_value)
output = clamp(GELU(tanh(a)), -1, 1)
```

**Operator formulas**

```text
GELU(v) = 0.5 * v * (1 + erf(v / sqrt(2)))
Swish(v) = v * sigmoid(v)
sigmoid(v) = 1 / (1 + exp(-v))
clamp(v, lo, hi) = min(hi, max(lo, v))
```

- Each linear layer computes `(x @ W^T)[b,j] = sum_k x[b,k] * W[j,k]`. Broadcast any layer bias across rows.

## Inputs and output

| Argument | Name | Type | Shape |
| --- | --- | --- | --- |
| `inputs[0]` | `x` | float32 | `[2, 128]` |
| `inputs[1]` | `add_value` | float32 | `[1024]` |
| `inputs[2]` | `matmul.weight` | float32 | `[1024, 128]` |
| `inputs[3]` | `matmul.bias` | float32 | `[1024]` |
| `output` | `output` | float32 | `[2, 1024]` |

## CUDA implementation

Implement `void solve(const Tensor* inputs, Tensor output, cudaStream_t stream)` in `solution.cu`. Launch kernels on `stream` and leave all inputs unchanged. Shapes are per instance. For each instance `b`, read each tensor at offset `b * tensor.count` and write `output.count` elements at offset `b * output.count`. Process all `output.instances` instances independently.
