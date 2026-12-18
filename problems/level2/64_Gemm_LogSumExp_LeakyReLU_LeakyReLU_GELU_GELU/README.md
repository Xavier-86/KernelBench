# 2/64 Gemm LogSumExp LeakyReLU LeakyReLU GELU GELU

## Formula and calculation

Compute `x @ linear.weightᵀ + linear.bias` for each row. Compute the log-sum-exp of each row. Apply leaky ReLU twice with negative slope 0.01, then apply GELU twice.

```text
z = x @ linear.weight^T + linear.bias
a = LSE_features(z)
b = LeakyReLU(LeakyReLU(a, 0.01), 0.01)
output = GELU(GELU(b))
```

**Operator formulas**

```text
LeakyReLU(v, a) = v if v >= 0, otherwise a * v
GELU(v) = 0.5 * v * (1 + erf(v / sqrt(2)))
LSE(v) = m + log(sum_j exp(v[j] - m)), where m = max_j v[j]
```

- Each linear layer computes `(x @ W^T)[b,j] = sum_k x[b,k] * W[j,k]`. Broadcast any layer bias across rows.
- Subscripts identify the reduction or normalization axes. Keep or remove singleton axes to match the output shape.

## Inputs and output

| Argument | Name | Type | Shape |
| --- | --- | --- | --- |
| `inputs[0]` | `x` | float32 | `[2, 128]` |
| `inputs[1]` | `linear.weight` | float32 | `[1024, 128]` |
| `inputs[2]` | `linear.bias` | float32 | `[1024]` |
| `output` | `output` | float32 | `[2, 1]` |

## CUDA implementation

Implement `void solve(const Tensor* inputs, Tensor output, cudaStream_t stream)` in `solution.cu`. Launch kernels on `stream` and leave all inputs unchanged. Shapes are per instance. For each instance `b`, read each tensor at offset `b * tensor.count` and write `output.count` elements at offset `b * output.count`. Process all `output.instances` instances independently.
