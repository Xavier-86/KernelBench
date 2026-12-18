# 3/24 EfficientNetB2

Compute the forward pass below for each instance and write the result of the last step to `output`.

## Inputs and output

| Argument | Name | Type | Shape |
| --- | --- | --- | --- |
| `inputs[0]` | `image` | float32 | `[2, 3, 16, 16]` |
| `inputs[1]` | `conv0_weight` | float32 | `[8, 3, 3, 3]` |
| `inputs[2]` | `conv0_bias` | float32 | `[8]` |
| `inputs[3]` | `conv2_weight` | float32 | `[16, 8, 1, 1]` |
| `inputs[4]` | `conv2_bias` | float32 | `[16]` |
| `inputs[5]` | `conv4_weight` | float32 | `[16, 1, 3, 3]` |
| `inputs[6]` | `conv4_bias` | float32 | `[16]` |
| `inputs[7]` | `shrink7_weight` | float32 | `[4, 16]` |
| `inputs[8]` | `shrink7_bias` | float32 | `[4]` |
| `inputs[9]` | `expand9_weight` | float32 | `[16, 4]` |
| `inputs[10]` | `expand9_bias` | float32 | `[16]` |
| `inputs[11]` | `conv11_weight` | float32 | `[8, 16, 1, 1]` |
| `inputs[12]` | `conv11_bias` | float32 | `[8]` |
| `inputs[13]` | `conv14_weight` | float32 | `[16, 8, 1, 1]` |
| `inputs[14]` | `conv14_bias` | float32 | `[16]` |
| `inputs[15]` | `conv16_weight` | float32 | `[16, 1, 3, 3]` |
| `inputs[16]` | `conv16_bias` | float32 | `[16]` |
| `inputs[17]` | `shrink19_weight` | float32 | `[4, 16]` |
| `inputs[18]` | `shrink19_bias` | float32 | `[4]` |
| `inputs[19]` | `expand21_weight` | float32 | `[16, 4]` |
| `inputs[20]` | `expand21_bias` | float32 | `[16]` |
| `inputs[21]` | `conv23_weight` | float32 | `[8, 16, 1, 1]` |
| `inputs[22]` | `conv23_bias` | float32 | `[8]` |
| `inputs[23]` | `conv25_weight` | float32 | `[16, 8, 1, 1]` |
| `inputs[24]` | `conv25_bias` | float32 | `[16]` |
| `inputs[25]` | `conv27_weight` | float32 | `[16, 1, 3, 3]` |
| `inputs[26]` | `conv27_bias` | float32 | `[16]` |
| `inputs[27]` | `shrink30_weight` | float32 | `[4, 16]` |
| `inputs[28]` | `shrink30_bias` | float32 | `[4]` |
| `inputs[29]` | `expand32_weight` | float32 | `[16, 4]` |
| `inputs[30]` | `expand32_bias` | float32 | `[16]` |
| `inputs[31]` | `conv34_weight` | float32 | `[8, 16, 1, 1]` |
| `inputs[32]` | `conv34_bias` | float32 | `[8]` |
| `inputs[33]` | `conv36_weight` | float32 | `[16, 8, 1, 1]` |
| `inputs[34]` | `conv36_bias` | float32 | `[16]` |
| `inputs[35]` | `conv38_weight` | float32 | `[16, 1, 3, 3]` |
| `inputs[36]` | `conv38_bias` | float32 | `[16]` |
| `inputs[37]` | `shrink41_weight` | float32 | `[4, 16]` |
| `inputs[38]` | `shrink41_bias` | float32 | `[4]` |
| `inputs[39]` | `expand43_weight` | float32 | `[16, 4]` |
| `inputs[40]` | `expand43_bias` | float32 | `[16]` |
| `inputs[41]` | `conv45_weight` | float32 | `[8, 16, 1, 1]` |
| `inputs[42]` | `conv45_bias` | float32 | `[8]` |
| `inputs[43]` | `classifier_weight` | float32 | `[10, 8]` |
| `inputs[44]` | `classifier_bias` | float32 | `[10]` |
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
sigmoid(x) = 1 / (1 + exp(-x))
SiLU(x) = x * sigmoid(x)
```

## Forward pass

Use `sN` for the result of step `N`. Each step takes the preceding result unless another source is specified. Write `output = s49`.

1. Apply `conv0` to `image` with a 3×3 kernel, stride 1, padding 1 and 1 group.
2. Apply ReLU.
3. Apply `conv2` to step 2 with a 1×1 kernel, stride 1, padding 0 and 1 group.
4. Apply SiLU.
5. Apply `conv4` to step 4 with a 3×3 kernel, stride 1, padding 1 and 16 groups.
6. Apply SiLU.
7. Apply 16×16 average pooling to step 6 with stride 16 and padding 0.
8. Compute `shrink7(flatten_per_sample(s7))` in row-major order.
9. Apply SiLU.
10. Compute `expand9(s9)` with the linear formula.
11. Multiply each channel of step 6 by the sigmoid of its value from step 10.
12. Apply `conv11` to step 11 with a 1×1 kernel, stride 1, padding 0 and 1 group.
13. Add `s2 + s12` elementwise.
14. Apply 2×2 max pooling to step 13 with stride 2 and padding 0.
15. Apply `conv14` to step 14 with a 1×1 kernel, stride 1, padding 0 and 1 group.
16. Apply SiLU.
17. Apply `conv16` to step 16 with a 3×3 kernel, stride 1, padding 1 and 16 groups.
18. Apply SiLU.
19. Apply 8×8 average pooling to step 18 with stride 8 and padding 0.
20. Compute `shrink19(flatten_per_sample(s19))` in row-major order.
21. Apply SiLU.
22. Compute `expand21(s21)` with the linear formula.
23. Multiply each channel of step 18 by the sigmoid of its value from step 22.
24. Apply `conv23` to step 23 with a 1×1 kernel, stride 1, padding 0 and 1 group.
25. Add `s14 + s24` elementwise.
26. Apply `conv25` to step 25 with a 1×1 kernel, stride 1, padding 0 and 1 group.
27. Apply SiLU.
28. Apply `conv27` to step 27 with a 3×3 kernel, stride 1, padding 1 and 16 groups.
29. Apply SiLU.
30. Apply 8×8 average pooling to step 29 with stride 8 and padding 0.
31. Compute `shrink30(flatten_per_sample(s30))` in row-major order.
32. Apply SiLU.
33. Compute `expand32(s32)` with the linear formula.
34. Multiply each channel of step 29 by the sigmoid of its value from step 33.
35. Apply `conv34` to step 34 with a 1×1 kernel, stride 1, padding 0 and 1 group.
36. Add `s25 + s35` elementwise.
37. Apply `conv36` to step 36 with a 1×1 kernel, stride 1, padding 0 and 1 group.
38. Apply SiLU.
39. Apply `conv38` to step 38 with a 3×3 kernel, stride 1, padding 1 and 16 groups.
40. Apply SiLU.
41. Apply 8×8 average pooling to step 40 with stride 8 and padding 0.
42. Compute `shrink41(flatten_per_sample(s41))` in row-major order.
43. Apply SiLU.
44. Compute `expand43(s43)` with the linear formula.
45. Multiply each channel of step 40 by the sigmoid of its value from step 44.
46. Apply `conv45` to step 45 with a 1×1 kernel, stride 1, padding 0 and 1 group.
47. Add `s36 + s46` elementwise.
48. Apply 8×8 average pooling to step 47 with stride 8 and padding 0.
49. Apply `classifier(flatten_per_sample(s48))` in row-major order.

## CUDA implementation

Implement `void solve(const Tensor* inputs, Tensor output, cudaStream_t stream)` in `solution.cu`. Launch kernels on `stream` and leave all inputs unchanged. Shapes are per instance. For each instance `b`, read each tensor at offset `b * tensor.count` and write `output.count` elements at offset `b * output.count`. Process all `output.instances` instances independently.
