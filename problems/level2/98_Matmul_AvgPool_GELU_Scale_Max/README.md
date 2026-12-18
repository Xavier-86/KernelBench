# 2/98 Matmul AvgPool GELU Scale Max

## Formula and calculation

1. Compute `x @ matmul.weightᵀ + matmul.bias` for each row.
2. Apply average pooling across each row with kernel 16, stride 16, padding 0 and dilation 1.
3. Apply GELU, multiply by 2 and take the maximum of each row.

```text
z = x @ matmul.weight^T + matmul.bias
output = max_features(2 * GELU(pool(z)))
```

**Operator formulas**

```text
pool(v)[p] = mean_t v[p * 16 - 0 + t * 1]
GELU(v) = 0.5 * v * (1 + erf(v / sqrt(2)))
```

- Each linear layer computes `(x @ W^T)[b,j] = sum_k x[b,k] * W[j,k]`. Broadcast any layer bias across rows.
- For pooling, `p` is the output position and `t` ranges over the specified kernel offsets.
- Subscripts identify the reduction or normalization axes. Keep or remove singleton axes to match the output shape.

## Inputs and output

| Argument | Name | Type | Shape |
| --- | --- | --- | --- |
| `inputs[0]` | `x` | float32 | `[2, 128]` |
| `inputs[1]` | `matmul.weight` | float32 | `[1024, 128]` |
| `inputs[2]` | `matmul.bias` | float32 | `[1024]` |
| `output` | `output` | float32 | `[2]` |

## CUDA implementation

Implement `void solve(const Tensor* inputs, Tensor output, cudaStream_t stream)` in `solution.cu`. Launch kernels on `stream` and leave all inputs unchanged. Shapes are per instance. For each instance `b`, read each tensor at offset `b * tensor.count` and write `output.count` elements at offset `b * output.count`. Process all `output.instances` instances independently.
