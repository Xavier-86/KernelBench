# 1/91 cumsum reverse

## Formula and calculation

For each row and column `j`, sum entries from `j` through the last column, inclusive.

```text
output[b,j] = sum_(j <= k < 128) x[b,k]
```

## Inputs and output

| Argument | Name | Type | Shape |
| --- | --- | --- | --- |
| `inputs[0]` | `x` | float32 | `[2, 128]` |
| `output` | `output` | float32 | `[2, 128]` |

## CUDA implementation

Implement `void solve(const Tensor* inputs, Tensor output, cudaStream_t stream)` in `solution.cu`. Launch kernels on `stream` and leave all inputs unchanged. Shapes are per instance. For each instance `b`, read each tensor at offset `b * tensor.count` and write `output.count` elements at offset `b * output.count`. Process all `output.instances` instances independently.
