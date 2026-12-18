# 3/18 SqueezeNet

Compute the forward pass below for each instance and write the result of the last step to `output`.

## Inputs and output

| Argument | Name | Type | Shape |
| --- | --- | --- | --- |
| `inputs[0]` | `image` | float32 | `[2, 3, 16, 16]` |
| `inputs[1]` | `conv0_weight` | float32 | `[8, 3, 3, 3]` |
| `inputs[2]` | `conv0_bias` | float32 | `[8]` |
| `inputs[3]` | `conv2_weight` | float32 | `[4, 8, 1, 1]` |
| `inputs[4]` | `conv2_bias` | float32 | `[4]` |
| `inputs[5]` | `conv4_weight` | float32 | `[8, 4, 1, 1]` |
| `inputs[6]` | `conv4_bias` | float32 | `[8]` |
| `inputs[7]` | `conv6_weight` | float32 | `[8, 4, 3, 3]` |
| `inputs[8]` | `conv6_bias` | float32 | `[8]` |
| `inputs[9]` | `conv10_weight` | float32 | `[4, 16, 1, 1]` |
| `inputs[10]` | `conv10_bias` | float32 | `[4]` |
| `inputs[11]` | `conv12_weight` | float32 | `[8, 4, 1, 1]` |
| `inputs[12]` | `conv12_bias` | float32 | `[8]` |
| `inputs[13]` | `conv14_weight` | float32 | `[8, 4, 3, 3]` |
| `inputs[14]` | `conv14_bias` | float32 | `[8]` |
| `inputs[15]` | `classifier_weight` | float32 | `[10, 16]` |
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

Use `sN` for the result of step `N`. Each step takes the preceding result unless another source is specified. Write `output = s19`.

1. Apply `conv0` to `image` with a 3×3 kernel, stride 1, padding 1 and 1 group.
2. Apply ReLU.
3. Apply `conv2` to step 2 with a 1×1 kernel, stride 1, padding 0 and 1 group.
4. Apply ReLU.
5. Apply `conv4` to step 4 with a 1×1 kernel, stride 1, padding 0 and 1 group.
6. Apply ReLU.
7. Apply `conv6` to step 4 with a 3×3 kernel, stride 1, padding 1 and 1 group.
8. Apply ReLU.
9. Concatenate the outputs of steps 6 and 8 along the channel axis in that order.
10. Apply 2×2 max pooling to step 9 with stride 2 and padding 0.
11. Apply `conv10` to step 10 with a 1×1 kernel, stride 1, padding 0 and 1 group.
12. Apply ReLU.
13. Apply `conv12` to step 12 with a 1×1 kernel, stride 1, padding 0 and 1 group.
14. Apply ReLU.
15. Apply `conv14` to step 12 with a 3×3 kernel, stride 1, padding 1 and 1 group.
16. Apply ReLU.
17. Concatenate the outputs of steps 14 and 16 along the channel axis in that order.
18. Apply 8×8 average pooling to step 17 with stride 8 and padding 0.
19. Apply `classifier(flatten_per_sample(s18))` in row-major order.

## CUDA implementation

Implement `void solve(const Tensor* inputs, Tensor output, cudaStream_t stream)` in `solution.cu`. Launch kernels on `stream` and leave all inputs unchanged. Shapes are per instance. For each instance `b`, read each tensor at offset `b * tensor.count` and write `output.count` elements at offset `b * output.count`. Process all `output.instances` instances independently.
