# 1/36 RMSNorm

## Formula and calculation

At each spatial position in each sample, compute the mean square across the 16 channels. Divide each channel value by `sqrt(mean_square + 1e-5)`.

```text
r = sqrt(mean_c(x[b,c,h,w]^2) + 1e-5)
output[b,c,h,w] = x[b,c,h,w] / r
```

## Inputs and output

| Argument | Name | Type | Shape |
| --- | --- | --- | --- |
| `inputs[0]` | `x` | float32 | `[2, 16, 32, 33]` |
| `output` | `output` | float32 | `[2, 16, 32, 33]` |

## CUDA implementation

Implement `void solve(const Tensor* inputs, Tensor output, cudaStream_t stream)` in `solution.cu`. Launch kernels on `stream` and leave all inputs unchanged. Shapes are per instance. For each instance `b`, read each tensor at offset `b * tensor.count` and write `output.count` elements at offset `b * output.count`. Process all `output.instances` instances independently.
