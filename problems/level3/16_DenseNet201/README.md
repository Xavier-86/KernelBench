# 3/16 DenseNet201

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
| `inputs[9]` | `conv11_weight` | float32 | `[8, 20, 1, 1]` |
| `inputs[10]` | `conv11_bias` | float32 | `[8]` |
| `inputs[11]` | `conv15_weight` | float32 | `[4, 8, 3, 3]` |
| `inputs[12]` | `conv15_bias` | float32 | `[4]` |
| `inputs[13]` | `conv18_weight` | float32 | `[4, 12, 3, 3]` |
| `inputs[14]` | `conv18_bias` | float32 | `[4]` |
| `inputs[15]` | `conv21_weight` | float32 | `[4, 16, 3, 3]` |
| `inputs[16]` | `conv21_bias` | float32 | `[4]` |
| `inputs[17]` | `conv24_weight` | float32 | `[4, 20, 3, 3]` |
| `inputs[18]` | `conv24_bias` | float32 | `[4]` |
| `inputs[19]` | `conv27_weight` | float32 | `[4, 24, 3, 3]` |
| `inputs[20]` | `conv27_bias` | float32 | `[4]` |
| `inputs[21]` | `classifier_weight` | float32 | `[10, 28]` |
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
avg_pool(x)[b,c,p] = mean_t x[b,c,s*p + t - P]
linear(x)[j] = bias[j] + sum_k x[k] * weight[j,k]
ReLU(x) = max(0, x)
```

## Forward pass

Use `sN` for the result of step `N`. Each step takes the preceding result unless another source is specified. Write `output = s31`.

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
12. Apply `conv11` to step 11 with a 1×1 kernel, stride 1, padding 0 and 1 group.
13. Apply ReLU.
14. Apply 2×2 average pooling to step 13 with stride 2 and padding 0.
15. Apply ReLU.
16. Apply `conv15` to step 15 with a 3×3 kernel, stride 1, padding 1 and 1 group.
17. Concatenate the outputs of steps 14 and 16 along the channel axis in that order.
18. Apply ReLU.
19. Apply `conv18` to step 18 with a 3×3 kernel, stride 1, padding 1 and 1 group.
20. Concatenate the outputs of steps 17 and 19 along the channel axis in that order.
21. Apply ReLU.
22. Apply `conv21` to step 21 with a 3×3 kernel, stride 1, padding 1 and 1 group.
23. Concatenate the outputs of steps 20 and 22 along the channel axis in that order.
24. Apply ReLU.
25. Apply `conv24` to step 24 with a 3×3 kernel, stride 1, padding 1 and 1 group.
26. Concatenate the outputs of steps 23 and 25 along the channel axis in that order.
27. Apply ReLU.
28. Apply `conv27` to step 27 with a 3×3 kernel, stride 1, padding 1 and 1 group.
29. Concatenate the outputs of steps 26 and 28 along the channel axis in that order.
30. Apply 8×8 average pooling to step 29 with stride 8 and padding 0.
31. Apply `classifier(flatten_per_sample(s30))` in row-major order.

## CUDA implementation

Implement `void solve(const Tensor* inputs, Tensor output, cudaStream_t stream)` in `solution.cu`. Launch kernels on `stream` and leave all inputs unchanged. Shapes are per instance. For each instance `b`, read each tensor at offset `b * tensor.count` and write `output.count` elements at offset `b * output.count`. Process all `output.instances` instances independently.
