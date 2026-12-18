# 1/33 BatchNorm

## Formula and calculation

Use the stored statistics for each channel. Ignore the batch counter.

```text
m = bn.running_mean[c]
var = bn.running_var[c]
z = (x[b,c,h,w] - m) / sqrt(var + 1e-5)
output[b,c,h,w] = z * bn.weight[c] + bn.bias[c]
```

## Inputs and output

| Argument | Name | Type | Shape |
| --- | --- | --- | --- |
| `inputs[0]` | `x` | float32 | `[2, 16, 32, 33]` |
| `inputs[1]` | `bn.weight` | float32 | `[16]` |
| `inputs[2]` | `bn.bias` | float32 | `[16]` |
| `inputs[3]` | `bn.running_mean` | float32 | `[16]` |
| `inputs[4]` | `bn.running_var` | float32 | `[16]` |
| `inputs[5]` | `bn.num_batches_tracked` | int64 | scalar |
| `output` | `output` | float32 | `[2, 16, 32, 33]` |

## CUDA implementation

Implement `void solve(const Tensor* inputs, Tensor output, cudaStream_t stream)` in `solution.cu`. Launch kernels on `stream` and leave all inputs unchanged. Shapes are per instance. For each instance `b`, read each tensor at offset `b * tensor.count` and write `output.count` elements at offset `b * output.count`. Process all `output.instances` instances independently.
