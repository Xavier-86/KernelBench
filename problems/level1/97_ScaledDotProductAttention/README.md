# 1/97 ScaledDotProductAttention

## Formula and calculation

Work independently for each sample and head. For each query `i`, compute scores against all 64 keys, normalize them and form a weighted sum of the values.

```text
score[i,j] = sum_k Q[i,k] * K[j,k] / sqrt(32)
m = max_j score[i,j]
w[j] = exp(score[i,j] - m)
output[i,d] = sum_j (w[j] * V[j,d]) / sum_j w[j]
```

## Inputs and output

| Argument | Name | Type | Shape |
| --- | --- | --- | --- |
| `inputs[0]` | `Q` | float32 | `[2, 2, 64, 32]` |
| `inputs[1]` | `K` | float32 | `[2, 2, 64, 32]` |
| `inputs[2]` | `V` | float32 | `[2, 2, 64, 32]` |
| `output` | `output` | float32 | `[2, 2, 64, 32]` |

## CUDA implementation

Implement `void solve(const Tensor* inputs, Tensor output, cudaStream_t stream)` in `solution.cu`. Launch kernels on `stream` and leave all inputs unchanged. Shapes are per instance. For each instance `b`, read each tensor at offset `b * tensor.count` and write `output.count` elements at offset `b * output.count`. Process all `output.instances` instances independently.
