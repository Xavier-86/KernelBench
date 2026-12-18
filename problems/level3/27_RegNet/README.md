# 3/27 RegNet

Compute the forward pass below for each instance and write the result of the last step to `output`.

## Inputs and output

| Argument | Name | Type | Shape |
| --- | --- | --- | --- |
| `inputs[0]` | `image` | float32 | `[2, 3, 16, 16]` |
| `inputs[1]` | `conv0_weight` | float32 | `[8, 3, 3, 3]` |
| `inputs[2]` | `conv0_bias` | float32 | `[8]` |
| `inputs[3]` | `conv2_weight` | float32 | `[4, 8, 1, 1]` |
| `inputs[4]` | `conv2_bias` | float32 | `[4]` |
| `inputs[5]` | `conv4_weight` | float32 | `[4, 2, 3, 3]` |
| `inputs[6]` | `conv4_bias` | float32 | `[4]` |
| `inputs[7]` | `conv6_weight` | float32 | `[8, 4, 1, 1]` |
| `inputs[8]` | `conv6_bias` | float32 | `[8]` |
| `inputs[9]` | `conv9_weight` | float32 | `[4, 8, 1, 1]` |
| `inputs[10]` | `conv9_bias` | float32 | `[4]` |
| `inputs[11]` | `conv11_weight` | float32 | `[4, 2, 3, 3]` |
| `inputs[12]` | `conv11_bias` | float32 | `[4]` |
| `inputs[13]` | `conv13_weight` | float32 | `[8, 4, 1, 1]` |
| `inputs[14]` | `conv13_bias` | float32 | `[8]` |
| `inputs[15]` | `conv17_weight` | float32 | `[4, 8, 1, 1]` |
| `inputs[16]` | `conv17_bias` | float32 | `[4]` |
| `inputs[17]` | `conv19_weight` | float32 | `[4, 2, 3, 3]` |
| `inputs[18]` | `conv19_bias` | float32 | `[4]` |
| `inputs[19]` | `conv21_weight` | float32 | `[8, 4, 1, 1]` |
| `inputs[20]` | `conv21_bias` | float32 | `[8]` |
| `inputs[21]` | `classifier_weight` | float32 | `[10, 8]` |
| `inputs[22]` | `classifier_bias` | float32 | `[10]` |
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

Use `sN` for the result of step `N`. Each step takes the preceding result unless another source is specified. Write `output = s26`.

1. Apply `conv0` to `image` with a 3×3 kernel, stride 1, padding 1 and 1 group.
2. Apply ReLU.
3. Apply `conv2` to step 2 with a 1×1 kernel, stride 1, padding 0 and 1 group.
4. Apply ReLU.
5. Apply `conv4` to step 4 with a 3×3 kernel, stride 1, padding 1 and 2 groups.
6. Apply ReLU.
7. Apply `conv6` to step 6 with a 1×1 kernel, stride 1, padding 0 and 1 group.
8. Add `s2 + s7` elementwise.
9. Apply ReLU.
10. Apply `conv9` to step 9 with a 1×1 kernel, stride 1, padding 0 and 1 group.
11. Apply ReLU.
12. Apply `conv11` to step 11 with a 3×3 kernel, stride 1, padding 1 and 2 groups.
13. Apply ReLU.
14. Apply `conv13` to step 13 with a 1×1 kernel, stride 1, padding 0 and 1 group.
15. Add `s9 + s14` elementwise.
16. Apply ReLU.
17. Apply 2×2 max pooling to step 16 with stride 2 and padding 0.
18. Apply `conv17` to step 17 with a 1×1 kernel, stride 1, padding 0 and 1 group.
19. Apply ReLU.
20. Apply `conv19` to step 19 with a 3×3 kernel, stride 1, padding 1 and 2 groups.
21. Apply ReLU.
22. Apply `conv21` to step 21 with a 1×1 kernel, stride 1, padding 0 and 1 group.
23. Add `s17 + s22` elementwise.
24. Apply ReLU.
25. Apply 8×8 average pooling to step 24 with stride 8 and padding 0.
26. Apply `classifier(flatten_per_sample(s25))` in row-major order.

## CUDA implementation

Implement `void solve(const Tensor* inputs, Tensor output, cudaStream_t stream)` in `solution.cu`. Launch kernels on `stream` and leave all inputs unchanged. Shapes are per instance. For each instance `b`, read each tensor at offset `b * tensor.count` and write `output.count` elements at offset `b * output.count`. Process all `output.instances` instances independently.
