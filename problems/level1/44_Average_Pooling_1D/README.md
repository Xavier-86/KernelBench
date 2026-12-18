# 1/44 Average Pooling 1D

## Formula and calculation

Apply average pooling per sample and channel with kernel 8, stride 1, padding 4 and dilation 1. Count padded zeros in the average. For each output position `p`, visit every kernel offset `t`. Compute the input coordinates componentwise.

```text
q(t) = p * 1 - 4 + t * 1
output[b,c,p] = sum_t x[b,c,q(t)] / 8
```

## Inputs and output

| Argument | Name | Type | Shape |
| --- | --- | --- | --- |
| `inputs[0]` | `x` | float32 | `[2, 8, 257]` |
| `output` | `output` | float32 | `[2, 8, 258]` |

## CUDA implementation

Implement `void solve(const Tensor* inputs, Tensor output, cudaStream_t stream)` in `solution.cu`. Launch kernels on `stream` and leave all inputs unchanged. Shapes are per instance. For each instance `b`, read each tensor at offset `b * tensor.count` and write `output.count` elements at offset `b * output.count`. Process all `output.instances` instances independently.
