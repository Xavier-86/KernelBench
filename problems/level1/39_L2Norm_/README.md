# 1/39 L2Norm

## Formula and calculation

Divide each element by the Euclidean norm of its row, `sqrt(sum(row²))`.

```text
r = sqrt(sum_j x[b,j]^2)
output[b,j] = x[b,j] / r
```

## Inputs and output

| Argument | Name | Type | Shape |
| --- | --- | --- | --- |
| `inputs[0]` | `x` | float32 | `[2, 257]` |
| `output` | `output` | float32 | `[2, 257]` |

## CUDA implementation

Implement `void solve(const Tensor* inputs, Tensor output, cudaStream_t stream)` in `solution.cu`. Launch kernels on `stream` and leave all inputs unchanged. Shapes are per instance. For each instance `b`, read each tensor at offset `b * tensor.count` and write `output.count` elements at offset `b * output.count`. Process all `output.instances` instances independently.
