# 2/97 Matmul BatchNorm BiasAdd Divide Swish

## Formula and calculation

Compute `x @ matmul.weightᵀ + matmul.bias` for each row. Apply batch normalization, add `bias[0]`, divide by 1 and apply Swish.

```text
z = x @ matmul.weight^T + matmul.bias
output = Swish((BN(z) + bias[0]) / 1)
```

**Operator formulas**

```text
BN(v) = (v - bn.running_mean) / sqrt(bn.running_var + 1e-5) * bn.weight + bn.bias
Swish(v) = v * sigmoid(v)
sigmoid(v) = 1 / (1 + exp(-v))
```

- Each linear layer computes `(x @ W^T)[b,j] = sum_k x[b,k] * W[j,k]`. Broadcast any layer bias across rows.
- Use the stored batch statistics per channel or feature. Ignore the batch counter.

## Inputs and output

| Argument | Name | Type | Shape |
| --- | --- | --- | --- |
| `inputs[0]` | `x` | float32 | `[2, 128]` |
| `inputs[1]` | `bias` | float32 | `[1]` |
| `inputs[2]` | `matmul.weight` | float32 | `[1024, 128]` |
| `inputs[3]` | `matmul.bias` | float32 | `[1024]` |
| `inputs[4]` | `bn.weight` | float32 | `[1024]` |
| `inputs[5]` | `bn.bias` | float32 | `[1024]` |
| `inputs[6]` | `bn.running_mean` | float32 | `[1024]` |
| `inputs[7]` | `bn.running_var` | float32 | `[1024]` |
| `inputs[8]` | `bn.num_batches_tracked` | int64 | scalar |
| `output` | `output` | float32 | `[2, 1024]` |

## CUDA implementation

Implement `void solve(const Tensor* inputs, Tensor output, cudaStream_t stream)` in `solution.cu`. Launch kernels on `stream` and leave all inputs unchanged. Shapes are per instance. For each instance `b`, read each tensor at offset `b * tensor.count` and write `output.count` elements at offset `b * output.count`. Process all `output.instances` instances independently.
