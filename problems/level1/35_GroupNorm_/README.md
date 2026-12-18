# 1/35 GroupNorm

## Formula and calculation

Split each sample into eight groups of two consecutive channels. Compute the mean and population variance over each group including both spatial axes.

```text
g = floor(c / 2)
R = x[b,2*g:2*g+2,:,:]
m = mean(R)
var = mean((R - m)^2)
z = (x[b,c,h,w] - m) / sqrt(var + 1e-5)
output[b,c,h,w] = z * gn.weight[c] + gn.bias[c]
```

## Inputs and output

| Argument | Name | Type | Shape |
| --- | --- | --- | --- |
| `inputs[0]` | `x` | float32 | `[2, 16, 32, 33]` |
| `inputs[1]` | `gn.weight` | float32 | `[16]` |
| `inputs[2]` | `gn.bias` | float32 | `[16]` |
| `output` | `output` | float32 | `[2, 16, 32, 33]` |

## CUDA implementation

Implement `void solve(const Tensor* inputs, Tensor output, cudaStream_t stream)` in `solution.cu`. Launch kernels on `stream` and leave all inputs unchanged. Shapes are per instance. For each instance `b`, read each tensor at offset `b * tensor.count` and write `output.count` elements at offset `b * output.count`. Process all `output.instances` instances independently.
