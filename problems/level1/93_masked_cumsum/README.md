# 1/93 masked cumsum

## Formula and calculation

Replace entries where `mask` is false with zero. Compute the inclusive cumulative sum along each row from left to right, writing a result at every position.

```text
v[b,k] = x[b,k] if mask[b,k] else 0
output[b,j] = sum_(0 <= k <= j) v[b,k]
```

## Inputs and output

| Argument | Name | Type | Shape |
| --- | --- | --- | --- |
| `inputs[0]` | `x` | float32 | `[2, 128]` |
| `inputs[1]` | `mask` | bool | `[2, 128]` |
| `output` | `output` | float32 | `[2, 128]` |

## CUDA implementation

Implement `void solve(const Tensor* inputs, Tensor output, cudaStream_t stream)` in `solution.cu`. Launch kernels on `stream` and leave all inputs unchanged. Shapes are per instance. For each instance `b`, read each tensor at offset `b * tensor.count` and write `output.count` elements at offset `b * output.count`. Process all `output.instances` instances independently.
