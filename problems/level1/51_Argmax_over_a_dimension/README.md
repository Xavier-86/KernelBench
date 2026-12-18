# 1/51 Argmax over a dimension

## Formula and calculation

Reduce axis 1 independently for each batch and column. For ties, return the first zero-based index.

```text
output[b,j] = argmax_k x[b,k,j]
```

## Inputs and output

| Argument | Name | Type | Shape |
| --- | --- | --- | --- |
| `inputs[0]` | `x` | float32 | `[2, 32, 33]` |
| `output` | `output` | int64 | `[2, 33]` |

## CUDA implementation

Implement `void solve(const Tensor* inputs, Tensor output, cudaStream_t stream)` in `solution.cu`. Launch kernels on `stream` and leave all inputs unchanged. Shapes are per instance. For each instance `b`, read each tensor at offset `b * tensor.count` and write `output.count` elements at offset `b * output.count`. Process all `output.instances` instances independently.
