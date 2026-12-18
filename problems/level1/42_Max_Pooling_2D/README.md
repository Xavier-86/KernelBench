# 1/42 Max Pooling 2D

## Formula and calculation

Apply max pooling per sample and channel with kernel 4×4, stride 1×1, padding 1×1 and dilation 1×1. Ignore out-of-bounds positions. For each output position `p`, visit every kernel offset `t`. Compute the input coordinates componentwise.

```text
q(t) = p * [1, 1] - [1, 1] + t * [1, 1]
output[b,c,p] = max_t x[b,c,q(t)]
```

## Inputs and output

| Argument | Name | Type | Shape |
| --- | --- | --- | --- |
| `inputs[0]` | `x` | float32 | `[2, 8, 24, 24]` |
| `output` | `output` | float32 | `[2, 8, 23, 23]` |

## CUDA implementation

Implement `void solve(const Tensor* inputs, Tensor output, cudaStream_t stream)` in `solution.cu`. Launch kernels on `stream` and leave all inputs unchanged. Shapes are per instance. For each instance `b`, read each tensor at offset `b * tensor.count` and write `output.count` elements at offset `b * output.count`. Process all `output.instances` instances independently.
