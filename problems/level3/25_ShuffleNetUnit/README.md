# 3/25 ShuffleNetUnit

Compute the forward pass below for each instance and write the result of the last step to `output`.

## Inputs and output

| Argument | Name | Type | Shape |
| --- | --- | --- | --- |
| `inputs[0]` | `image` | float32 | `[2, 3, 16, 16]` |
| `inputs[1]` | `conv0_weight` | float32 | `[8, 3, 3, 3]` |
| `inputs[2]` | `conv0_bias` | float32 | `[8]` |
| `inputs[3]` | `conv2_weight` | float32 | `[8, 4, 1, 1]` |
| `inputs[4]` | `conv2_bias` | float32 | `[8]` |
| `inputs[5]` | `conv5_weight` | float32 | `[8, 1, 3, 3]` |
| `inputs[6]` | `conv5_bias` | float32 | `[8]` |
| `inputs[7]` | `conv7_weight` | float32 | `[8, 4, 1, 1]` |
| `inputs[8]` | `conv7_bias` | float32 | `[8]` |
| `output` | `output` | float32 | `[2, 8, 16, 16]` |

## Formula and calculation

Use NCHW order. For a convolution with `G` groups, stride `s` and padding `P`, let `C` and `O` be the input and output channel counts. Sum over local channels `j` from 0 to `C/G - 1` and all kernel offsets `t`. Treat out-of-bounds inputs as zero.

```text
g = floor(o / (O/G))
c = g * (C/G) + j
conv(x)[b,o,p] = bias[o] + sum_(j,t) weight[o,j,t] * x[b,c,s*p + t - P]
ReLU(x) = max(0, x)
```

## Forward pass

Use `sN` for the result of step `N`. Each step takes the preceding result unless another source is specified. Write `output = s10`.

1. Apply `conv0` to `image` with a 3×3 kernel, stride 1, padding 1 and 1 group.
2. Apply ReLU.
3. Apply `conv2` to step 2 with a 1×1 kernel, stride 1, padding 0 and 2 groups.
4. Apply ReLU.
5. Interleave the two groups. For output channel `c`, take input channel `4 * (c % 2) + floor(c / 2)`.
6. Apply `conv5` to step 5 with a 3×3 kernel, stride 1, padding 1 and 8 groups.
7. Apply ReLU.
8. Apply `conv7` to step 7 with a 1×1 kernel, stride 1, padding 0 and 2 groups.
9. Add `s2 + s8` elementwise.
10. Apply ReLU.

## CUDA implementation

Implement `void solve(const Tensor* inputs, Tensor output, cudaStream_t stream)` in `solution.cu`. Launch kernels on `stream` and leave all inputs unchanged. Shapes are per instance. For each instance `b`, read each tensor at offset `b * tensor.count` and write `output.count` elements at offset `b * output.count`. Process all `output.instances` instances independently.
