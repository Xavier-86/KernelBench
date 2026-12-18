# 3/7 GoogleNetInceptionV1

Compute the forward pass below for each instance and write the result of the last step to `output`.

## Inputs and output

| Argument | Name | Type | Shape |
| --- | --- | --- | --- |
| `inputs[0]` | `image` | float32 | `[2, 3, 16, 16]` |
| `inputs[1]` | `conv0_weight` | float32 | `[8, 3, 3, 3]` |
| `inputs[2]` | `conv0_bias` | float32 | `[8]` |
| `inputs[3]` | `conv2_weight` | float32 | `[4, 8, 1, 1]` |
| `inputs[4]` | `conv2_bias` | float32 | `[4]` |
| `inputs[5]` | `conv4_weight` | float32 | `[4, 8, 1, 1]` |
| `inputs[6]` | `conv4_bias` | float32 | `[4]` |
| `inputs[7]` | `conv6_weight` | float32 | `[4, 4, 3, 3]` |
| `inputs[8]` | `conv6_bias` | float32 | `[4]` |
| `inputs[9]` | `conv8_weight` | float32 | `[4, 8, 1, 1]` |
| `inputs[10]` | `conv8_bias` | float32 | `[4]` |
| `inputs[11]` | `conv10_weight` | float32 | `[4, 4, 5, 5]` |
| `inputs[12]` | `conv10_bias` | float32 | `[4]` |
| `inputs[13]` | `conv14_weight` | float32 | `[4, 8, 1, 1]` |
| `inputs[14]` | `conv14_bias` | float32 | `[4]` |
| `inputs[15]` | `conv19_weight` | float32 | `[4, 16, 1, 1]` |
| `inputs[16]` | `conv19_bias` | float32 | `[4]` |
| `inputs[17]` | `conv21_weight` | float32 | `[4, 16, 1, 1]` |
| `inputs[18]` | `conv21_bias` | float32 | `[4]` |
| `inputs[19]` | `conv23_weight` | float32 | `[4, 4, 3, 3]` |
| `inputs[20]` | `conv23_bias` | float32 | `[4]` |
| `inputs[21]` | `conv25_weight` | float32 | `[4, 16, 1, 1]` |
| `inputs[22]` | `conv25_bias` | float32 | `[4]` |
| `inputs[23]` | `conv27_weight` | float32 | `[4, 4, 5, 5]` |
| `inputs[24]` | `conv27_bias` | float32 | `[4]` |
| `inputs[25]` | `conv31_weight` | float32 | `[4, 16, 1, 1]` |
| `inputs[26]` | `conv31_bias` | float32 | `[4]` |
| `inputs[27]` | `classifier_weight` | float32 | `[10, 16]` |
| `inputs[28]` | `classifier_bias` | float32 | `[10]` |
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

Use `sN` for the result of step `N`. Each step takes the preceding result unless another source is specified. Write `output = s37`.

1. Apply `conv0` to `image` with a 3×3 kernel, stride 1, padding 1 and 1 group.
2. Apply ReLU.
3. Apply `conv2` to step 2 with a 1×1 kernel, stride 1, padding 0 and 1 group.
4. Apply ReLU.
5. Apply `conv4` to step 2 with a 1×1 kernel, stride 1, padding 0 and 1 group.
6. Apply ReLU.
7. Apply `conv6` to step 6 with a 3×3 kernel, stride 1, padding 1 and 1 group.
8. Apply ReLU.
9. Apply `conv8` to step 2 with a 1×1 kernel, stride 1, padding 0 and 1 group.
10. Apply ReLU.
11. Apply `conv10` to step 10 with a 5×5 kernel, stride 1, padding 2 and 1 group.
12. Apply ReLU.
13. Apply 3×3 max pooling to step 2 with stride 1 and padding 1.
14. Concatenate the outputs of steps 4 and 8 along the channel axis in that order.
15. Apply `conv14` to step 13 with a 1×1 kernel, stride 1, padding 0 and 1 group.
16. Apply ReLU.
17. Concatenate the outputs of steps 12 and 16 along the channel axis in that order.
18. Concatenate the outputs of steps 14 and 17 along the channel axis in that order.
19. Apply 2×2 max pooling to step 18 with stride 2 and padding 0.
20. Apply `conv19` to step 19 with a 1×1 kernel, stride 1, padding 0 and 1 group.
21. Apply ReLU.
22. Apply `conv21` to step 19 with a 1×1 kernel, stride 1, padding 0 and 1 group.
23. Apply ReLU.
24. Apply `conv23` to step 23 with a 3×3 kernel, stride 1, padding 1 and 1 group.
25. Apply ReLU.
26. Apply `conv25` to step 19 with a 1×1 kernel, stride 1, padding 0 and 1 group.
27. Apply ReLU.
28. Apply `conv27` to step 27 with a 5×5 kernel, stride 1, padding 2 and 1 group.
29. Apply ReLU.
30. Apply 3×3 max pooling to step 19 with stride 1 and padding 1.
31. Concatenate the outputs of steps 21 and 25 along the channel axis in that order.
32. Apply `conv31` to step 30 with a 1×1 kernel, stride 1, padding 0 and 1 group.
33. Apply ReLU.
34. Concatenate the outputs of steps 29 and 33 along the channel axis in that order.
35. Concatenate the outputs of steps 31 and 34 along the channel axis in that order.
36. Apply 8×8 average pooling to step 35 with stride 8 and padding 0.
37. Apply `classifier(flatten_per_sample(s36))` in row-major order.

## CUDA implementation

Implement `void solve(const Tensor* inputs, Tensor output, cudaStream_t stream)` in `solution.cu`. Launch kernels on `stream` and leave all inputs unchanged. Shapes are per instance. For each instance `b`, read each tensor at offset `b * tensor.count` and write `output.count` elements at offset `b * output.count`. Process all `output.instances` instances independently.
