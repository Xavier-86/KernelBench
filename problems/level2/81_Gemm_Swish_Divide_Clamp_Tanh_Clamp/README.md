# 2/81 Gemm Swish Divide Clamp Tanh Clamp

## Formula and calculation

Compute `x @ gemm.weightᵀ + gemm.bias` for each row. Apply Swish, divide by 2 and clamp to `[-1, 1]`. Apply tanh and clamp again to `[-1, 1]`.

```text
z = x @ gemm.weight^T + gemm.bias
a = clamp(Swish(z) / 2, -1, 1)
output = clamp(tanh(a), -1, 1)
```

**Operator formulas**

```text
Swish(v) = v * sigmoid(v)
sigmoid(v) = 1 / (1 + exp(-v))
clamp(v, lo, hi) = min(hi, max(lo, v))
```

- Each linear layer computes `(x @ W^T)[b,j] = sum_k x[b,k] * W[j,k]`. Broadcast any layer bias across rows.

## Inputs and output

| Argument | Name | Type | Shape |
| --- | --- | --- | --- |
| `inputs[0]` | `x` | float32 | `[2, 128]` |
| `inputs[1]` | `gemm.weight` | float32 | `[1024, 128]` |
| `inputs[2]` | `gemm.bias` | float32 | `[1024]` |
| `output` | `output` | float32 | `[2, 1024]` |

## CUDA implementation

Implement `void solve(const Tensor* inputs, Tensor output, cudaStream_t stream)` in `solution.cu`. Launch kernels on `stream` and leave all inputs unchanged. Shapes are per instance. For each instance `b`, read each tensor at offset `b * tensor.count` and write `output.count` elements at offset `b * output.count`. Process all `output.instances` instances independently.
