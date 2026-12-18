# 2/56 Matmul Sigmoid Sum

## Formula and calculation

Compute `x @ linear.weightᵀ + linear.bias` for each row. Apply sigmoid and sum each row.

```text
z = x @ linear.weight^T + linear.bias
output = sum_features(sigmoid(z))
```

**Operator formulas**

```text
sigmoid(v) = 1 / (1 + exp(-v))
```

- Each linear layer computes `(x @ W^T)[b,j] = sum_k x[b,k] * W[j,k]`. Broadcast any layer bias across rows.
- Subscripts identify the reduction or normalization axes. Keep or remove singleton axes to match the output shape.

## Inputs and output

| Argument | Name | Type | Shape |
| --- | --- | --- | --- |
| `inputs[0]` | `x` | float32 | `[2, 128]` |
| `inputs[1]` | `linear.weight` | float32 | `[128, 128]` |
| `inputs[2]` | `linear.bias` | float32 | `[128]` |
| `output` | `output` | float32 | `[2, 1]` |

## CUDA implementation

Implement `void solve(const Tensor* inputs, Tensor output, cudaStream_t stream)` in `solution.cu`. Launch kernels on `stream` and leave all inputs unchanged. Shapes are per instance. For each instance `b`, read each tensor at offset `b * tensor.count` and write `output.count` elements at offset `b * output.count`. Process all `output.instances` instances independently.
