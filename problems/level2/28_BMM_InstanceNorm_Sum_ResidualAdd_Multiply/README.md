# 2/28 BMM InstanceNorm Sum ResidualAdd Multiply

## Formula and calculation

1. Compute `x @ bmm.weightᵀ + bmm.bias` for each row. Normalize each row over all 1024 features using population variance and epsilon 1e-5 without an affine transform.
2. Add `y` elementwise and multiply the sum by `y`.

```text
z = x @ bmm.weight^T + bmm.bias
a = normalize_features(z)
output = (a + y) * y
```

**Operator formulas**

```text
normalize(v) = (v - mean(v)) / sqrt(mean((v - mean(v))^2) + 1e-5)
```

- Each linear layer computes `(x @ W^T)[b,j] = sum_k x[b,k] * W[j,k]`. Broadcast any layer bias across rows.
- Subscripts identify the reduction or normalization axes. Keep or remove singleton axes to match the output shape.

## Inputs and output

| Argument | Name | Type | Shape |
| --- | --- | --- | --- |
| `inputs[0]` | `x` | float32 | `[2, 128]` |
| `inputs[1]` | `y` | float32 | `[2, 1024]` |
| `inputs[2]` | `bmm.weight` | float32 | `[1024, 128]` |
| `inputs[3]` | `bmm.bias` | float32 | `[1024]` |
| `output` | `output` | float32 | `[2, 1024]` |

## CUDA implementation

Implement `void solve(const Tensor* inputs, Tensor output, cudaStream_t stream)` in `solution.cu`. Launch kernels on `stream` and leave all inputs unchanged. Shapes are per instance. For each instance `b`, read each tensor at offset `b * tensor.count` and write `output.count` elements at offset `b * output.count`. Process all `output.instances` instances independently.
