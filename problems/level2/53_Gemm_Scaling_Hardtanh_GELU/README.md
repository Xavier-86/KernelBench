# 2/53 Gemm Scaling Hardtanh GELU

## Formula and calculation

Compute `x @ gemm.weightᵀ + gemm.bias` for each row. Multiply by 0.5, clamp to `[-2, 2]` and apply GELU.

```text
z = x @ gemm.weight^T + gemm.bias
output = GELU(clamp(0.5 * z, -2, 2))
```

**Operator formulas**

```text
GELU(v) = 0.5 * v * (1 + erf(v / sqrt(2)))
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
