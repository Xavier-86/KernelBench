# 1/34 InstanceNorm

## Formula and calculation

Normalize each sample and channel independently over its height and width.

```text
R = x[b,c,:,:]
m = mean(R)
var = mean((R - m)^2)
z = (x[b,c,h,w] - m) / sqrt(var + 1e-5)
output[b,c,h,w] = z
```

## Inputs and output

| Argument | Name | Type | Shape |
| --- | --- | --- | --- |
| `inputs[0]` | `x` | float32 | `[2, 16, 32, 33]` |
| `output` | `output` | float32 | `[2, 16, 32, 33]` |

## CUDA implementation

Implement `void solve(const Tensor* inputs, Tensor output, cudaStream_t stream)` in `solution.cu`. Launch kernels on `stream` and leave all inputs unchanged. Shapes are per instance. For each instance `b`, read each tensor at offset `b * tensor.count` and write `output.count` elements at offset `b * output.count`. Process all `output.instances` instances independently.
