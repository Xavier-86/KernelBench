# 3/14 DenseNet121DenseBlock

Compute the forward pass below for each instance and write the result of the last step to `output`.

## Inputs and output

| Argument | Name | Type | Shape |
| --- | --- | --- | --- |
| `inputs[0]` | `image` | float32 | `[2, 3, 16, 16]` |
| `inputs[1]` | `conv0_weight` | float32 | `[8, 3, 3, 3]` |
| `inputs[2]` | `conv0_bias` | float32 | `[8]` |
| `inputs[3]` | `conv3_weight` | float32 | `[4, 8, 3, 3]` |
| `inputs[4]` | `conv3_bias` | float32 | `[4]` |
| `inputs[5]` | `conv6_weight` | float32 | `[4, 12, 3, 3]` |
| `inputs[6]` | `conv6_bias` | float32 | `[4]` |
| `inputs[7]` | `conv9_weight` | float32 | `[4, 16, 3, 3]` |
| `inputs[8]` | `conv9_bias` | float32 | `[4]` |
| `output` | `output` | float32 | `[2, 20, 16, 16]` |

## Formula and calculation

Use NCHW order. For a convolution with `G` groups, stride `s` and padding `P`, let `C` and `O` be the input and output channel counts. Sum over local channels `j` from 0 to `C/G - 1` and all kernel offsets `t`. Treat out-of-bounds inputs as zero.

```text
g = floor(o / (O/G))
c = g * (C/G) + j
conv(x)[b,o,p] = bias[o] + sum_(j,t) weight[o,j,t] * x[b,c,s*p + t - P]
ReLU(x) = max(0, x)
```

## Forward pass

Use `sN` for the result of step `N`. Each step takes the preceding result unless another source is specified. Write `output = s11`.

1. Apply `conv0` to `image` with a 3×3 kernel, stride 1, padding 1 and 1 group.
2. Apply ReLU.
3. Apply ReLU.
4. Apply `conv3` to step 3 with a 3×3 kernel, stride 1, padding 1 and 1 group.
5. Concatenate the outputs of steps 2 and 4 along the channel axis in that order.
6. Apply ReLU.
7. Apply `conv6` to step 6 with a 3×3 kernel, stride 1, padding 1 and 1 group.
8. Concatenate the outputs of steps 5 and 7 along the channel axis in that order.
9. Apply ReLU.
10. Apply `conv9` to step 9 with a 3×3 kernel, stride 1, padding 1 and 1 group.
11. Concatenate the outputs of steps 8 and 10 along the channel axis in that order.

## CUDA implementation

Implement `void solve(const Tensor* inputs, Tensor output, cudaStream_t stream)` in `solution.cu`. Launch kernels on `stream` and leave all inputs unchanged. Shapes are per instance. For each instance `b`, read each tensor at offset `b * tensor.count` and write `output.count` elements at offset `b * output.count`. Process all `output.instances` instances independently.
