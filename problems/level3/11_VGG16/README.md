# 3/11 VGG16

Compute the forward pass below for each instance and write the result of the last step to `output`.

## Inputs and output

| Argument | Name | Type | Shape |
| --- | --- | --- | --- |
| `inputs[0]` | `image` | float32 | `[2, 3, 16, 16]` |
| `inputs[1]` | `conv0_weight` | float32 | `[8, 3, 3, 3]` |
| `inputs[2]` | `conv0_bias` | float32 | `[8]` |
| `inputs[3]` | `conv2_weight` | float32 | `[8, 8, 3, 3]` |
| `inputs[4]` | `conv2_bias` | float32 | `[8]` |
| `inputs[5]` | `conv5_weight` | float32 | `[8, 8, 3, 3]` |
| `inputs[6]` | `conv5_bias` | float32 | `[8]` |
| `inputs[7]` | `conv7_weight` | float32 | `[8, 8, 3, 3]` |
| `inputs[8]` | `conv7_bias` | float32 | `[8]` |
| `inputs[9]` | `conv10_weight` | float32 | `[8, 8, 3, 3]` |
| `inputs[10]` | `conv10_bias` | float32 | `[8]` |
| `inputs[11]` | `conv12_weight` | float32 | `[8, 8, 3, 3]` |
| `inputs[12]` | `conv12_bias` | float32 | `[8]` |
| `inputs[13]` | `conv14_weight` | float32 | `[8, 8, 3, 3]` |
| `inputs[14]` | `conv14_bias` | float32 | `[8]` |
| `inputs[15]` | `conv17_weight` | float32 | `[8, 8, 3, 3]` |
| `inputs[16]` | `conv17_bias` | float32 | `[8]` |
| `inputs[17]` | `conv19_weight` | float32 | `[8, 8, 3, 3]` |
| `inputs[18]` | `conv19_bias` | float32 | `[8]` |
| `inputs[19]` | `conv21_weight` | float32 | `[8, 8, 3, 3]` |
| `inputs[20]` | `conv21_bias` | float32 | `[8]` |
| `inputs[21]` | `conv24_weight` | float32 | `[8, 8, 3, 3]` |
| `inputs[22]` | `conv24_bias` | float32 | `[8]` |
| `inputs[23]` | `conv26_weight` | float32 | `[8, 8, 3, 3]` |
| `inputs[24]` | `conv26_bias` | float32 | `[8]` |
| `inputs[25]` | `conv28_weight` | float32 | `[8, 8, 3, 3]` |
| `inputs[26]` | `conv28_bias` | float32 | `[8]` |
| `inputs[27]` | `hidden_weight` | float32 | `[16, 8]` |
| `inputs[28]` | `hidden_bias` | float32 | `[16]` |
| `inputs[29]` | `classifier_weight` | float32 | `[10, 16]` |
| `inputs[30]` | `classifier_bias` | float32 | `[10]` |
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
linear(x)[j] = bias[j] + sum_k x[k] * weight[j,k]
ReLU(x) = max(0, x)
```

## Forward pass

Use `sN` for the result of step `N`. Each step takes the preceding result unless another source is specified. Write `output = s33`.

1. Apply `conv0` to `image` with a 3×3 kernel, stride 1, padding 1 and 1 group.
2. Apply ReLU.
3. Apply `conv2` to step 2 with a 3×3 kernel, stride 1, padding 1 and 1 group.
4. Apply ReLU.
5. Apply 2×2 max pooling to step 4 with stride 2 and padding 0.
6. Apply `conv5` to step 5 with a 3×3 kernel, stride 1, padding 1 and 1 group.
7. Apply ReLU.
8. Apply `conv7` to step 7 with a 3×3 kernel, stride 1, padding 1 and 1 group.
9. Apply ReLU.
10. Apply 2×2 max pooling to step 9 with stride 2 and padding 0.
11. Apply `conv10` to step 10 with a 3×3 kernel, stride 1, padding 1 and 1 group.
12. Apply ReLU.
13. Apply `conv12` to step 12 with a 3×3 kernel, stride 1, padding 1 and 1 group.
14. Apply ReLU.
15. Apply `conv14` to step 14 with a 3×3 kernel, stride 1, padding 1 and 1 group.
16. Apply ReLU.
17. Apply 2×2 max pooling to step 16 with stride 2 and padding 0.
18. Apply `conv17` to step 17 with a 3×3 kernel, stride 1, padding 1 and 1 group.
19. Apply ReLU.
20. Apply `conv19` to step 19 with a 3×3 kernel, stride 1, padding 1 and 1 group.
21. Apply ReLU.
22. Apply `conv21` to step 21 with a 3×3 kernel, stride 1, padding 1 and 1 group.
23. Apply ReLU.
24. Apply 2×2 max pooling to step 23 with stride 2 and padding 0.
25. Apply `conv24` to step 24 with a 3×3 kernel, stride 1, padding 1 and 1 group.
26. Apply ReLU.
27. Apply `conv26` to step 26 with a 3×3 kernel, stride 1, padding 1 and 1 group.
28. Apply ReLU.
29. Apply `conv28` to step 28 with a 3×3 kernel, stride 1, padding 1 and 1 group.
30. Apply ReLU.
31. Compute `hidden(flatten_per_sample(s30))` in row-major order.
32. Apply ReLU.
33. Apply `classifier(flatten_per_sample(s32))` in row-major order.

## CUDA implementation

Implement `void solve(const Tensor* inputs, Tensor output, cudaStream_t stream)` in `solution.cu`. Launch kernels on `stream` and leave all inputs unchanged. Shapes are per instance. For each instance `b`, read each tensor at offset `b * tensor.count` and write `output.count` elements at offset `b * output.count`. Process all `output.instances` instances independently.
