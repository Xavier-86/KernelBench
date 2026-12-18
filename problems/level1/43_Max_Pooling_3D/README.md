# 1/43 Max Pooling 3D

## Formula and calculation

Apply max pooling per sample and channel with kernel 3×3×3, stride 2×2×2, padding 1×1×1 and dilation 3×3×3. Ignore out-of-bounds positions. For each output position `p`, visit every kernel offset `t`. Compute the input coordinates componentwise.

```text
q(t) = p * [2, 2, 2] - [1, 1, 1] + t * [3, 3, 3]
output[b,c,p] = max_t x[b,c,q(t)]
```

## Inputs and output

| Argument | Name | Type | Shape |
| --- | --- | --- | --- |
| `inputs[0]` | `x` | float32 | `[2, 8, 32, 33, 16]` |
| `output` | `output` | float32 | `[2, 8, 14, 15, 6]` |

## CUDA implementation

Implement `void solve(const Tensor* inputs, Tensor output, cudaStream_t stream)` in `solution.cu`. Launch kernels on `stream` and leave all inputs unchanged. Shapes are per instance. For each instance `b`, read each tensor at offset `b * tensor.count` and write `output.count` elements at offset `b * output.count`. Process all `output.instances` instances independently.
