# 3/26 ShuffleNet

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
| `inputs[9]` | `conv11_weight` | float32 | `[8, 4, 1, 1]` |
| `inputs[10]` | `conv11_bias` | float32 | `[8]` |
| `inputs[11]` | `conv14_weight` | float32 | `[8, 1, 3, 3]` |
| `inputs[12]` | `conv14_bias` | float32 | `[8]` |
| `inputs[13]` | `conv16_weight` | float32 | `[8, 4, 1, 1]` |
| `inputs[14]` | `conv16_bias` | float32 | `[8]` |
| `inputs[15]` | `classifier_weight` | float32 | `[10, 8]` |
| `inputs[16]` | `classifier_bias` | float32 | `[10]` |
| `output` | `output` | float32 | `[2, 10]` |

## Formula and calculation

Use NCHW order. For a convolution with `G` groups, stride `s` and padding `P`, let `C` and `O` be the input and output channel counts. Sum over local channels `j` from 0 to `C/G - 1` and all kernel offsets `t`. Treat out-of-bounds inputs as zero.

For pooling, use the same spatial coordinates within each channel. Max pooling ignores out-of-bounds positions. Average pooling divides the sum by the full kernel area.

For each linear layer, use the weight and bias with the corresponding name. Apply the transform to each row independently.

```text
g = floor(o / (O/G))
c = g * (C/G) + j
conv(x)[b,o,p] = bias[o] + sum_(j,t) weight[o,j,t] * x[b,c,s*p + t - P]
max_pool(x)[b,c,p] = max_t x[b,c,s*p + t - P]
avg_pool(x)[b,c,p] = mean_t x[b,c,s*p + t - P]
linear(x)[j] = bias[j] + sum_k x[k] * weight[j,k]
ReLU(x) = max(0, x)
```

## Forward pass

Use `sN` for the result of step `N`. Each step takes the preceding result unless another source is specified. Write `output = s21`.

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
11. Apply 2×2 max pooling to step 10 with stride 2 and padding 0.
12. Apply `conv11` to step 11 with a 1×1 kernel, stride 1, padding 0 and 2 groups.
13. Apply ReLU.
14. Interleave the two groups. For output channel `c`, take input channel `4 * (c % 2) + floor(c / 2)`.
15. Apply `conv14` to step 14 with a 3×3 kernel, stride 1, padding 1 and 8 groups.
16. Apply ReLU.
17. Apply `conv16` to step 16 with a 1×1 kernel, stride 1, padding 0 and 2 groups.
18. Add `s11 + s17` elementwise.
19. Apply ReLU.
20. Apply 8×8 average pooling to step 19 with stride 8 and padding 0.
21. Apply `classifier(flatten_per_sample(s20))` in row-major order.

## CUDA implementation

Implement `void solve(const Tensor* inputs, Tensor output, cudaStream_t stream)` in `solution.cu`. Launch kernels on `stream` and leave all inputs unchanged. Shapes are per instance. For each instance `b`, read each tensor at offset `b * tensor.count` and write `output.count` elements at offset `b * output.count`. Process all `output.instances` instances independently.
