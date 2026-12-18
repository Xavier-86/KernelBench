# 2/1 Conv2D ReLU BiasAdd

## Formula and calculation

Apply a 3×3 NCHW cross-correlation with `conv.weight`, unit stride and dilation, no padding and one group. Add `conv.bias` per output channel, apply ReLU, then add the separate `bias` per channel.

```text
z[b,o,h,w] = conv.bias[o] + sum_(c,r,s) x[b,c,h+r,w+s] * conv.weight[o,c,r,s]
output = ReLU(z) + bias
```

**Operator formulas**

```text
ReLU(v) = max(0, v)
```

- Sum over all input channels `c` and kernel offsets `r,s` from 0 through 2.

## Inputs and output

| Argument | Name | Type | Small | Medium | Large |
| --- | --- | --- | --- | --- | --- |
| `inputs[0]` | `x` | float32 | `[1, 2, 5, 7]` | `[2, 3, 11, 9]` | `[128, 64, 128, 128]` |
| `inputs[1]` | `bias` | float32 | `[8, 1, 1]` | `[8, 1, 1]` | `[128, 1, 1]` |
| `inputs[2]` | `conv.weight` | float32 | `[8, 2, 3, 3]` | `[8, 3, 3, 3]` | `[128, 64, 3, 3]` |
| `inputs[3]` | `conv.bias` | float32 | `[8]` | `[8]` | `[128]` |
| `output` | `output` | float32 | `[1, 8, 3, 5]` | `[2, 8, 9, 7]` | `[128, 128, 126, 126]` |

## CUDA implementation

Implement `void solve(const Tensor* inputs, Tensor output, cudaStream_t stream)` in `solution.cu`. Launch kernels on `stream` and leave all inputs unchanged. Use the runtime tensor dimensions and write all `output.count` elements for every listed shape.
