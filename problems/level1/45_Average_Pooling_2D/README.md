# 1/45 Average Pooling 2D

## Formula and calculation

Apply average pooling per sample and channel with kernel 11×11, stride 11×11, padding 0×0 and dilation 1×1. For each output position `p`, visit every kernel offset `t`. Compute the input coordinates componentwise.

```text
q(t) = p * [11, 11] - [0, 0] + t * [1, 1]
output[b,c,p] = sum_t x[b,c,q(t)] / 121
```

## Inputs and output

| Argument | Name | Type | Shape |
| --- | --- | --- | --- |
| `inputs[0]` | `x` | float32 | `[2, 8, 24, 24]` |
| `output` | `output` | float32 | `[2, 8, 2, 2]` |

## CUDA implementation

Implement `void solve(const Tensor* inputs, Tensor output, cudaStream_t stream)` in `solution.cu`. Launch kernels on `stream` and leave all inputs unchanged. Shapes are per instance. For each instance `b`, read each tensor at offset `b * tensor.count` and write `output.count` elements at offset `b * output.count`. Process all `output.instances` instances independently.
