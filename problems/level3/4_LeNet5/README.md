# 3/4 LeNet5

Compute the forward pass below for each instance and write the result of the last step to `output`.

## Inputs and output

| Argument | Name | Type | Shape |
| --- | --- | --- | --- |
| `inputs[0]` | `image` | float32 | `[2, 3, 16, 16]` |
| `inputs[1]` | `conv0_weight` | float32 | `[8, 3, 5, 5]` |
| `inputs[2]` | `conv0_bias` | float32 | `[8]` |
| `inputs[3]` | `conv3_weight` | float32 | `[8, 8, 5, 5]` |
| `inputs[4]` | `conv3_bias` | float32 | `[8]` |
| `inputs[5]` | `hidden_weight` | float32 | `[16, 128]` |
| `inputs[6]` | `hidden_bias` | float32 | `[16]` |
| `inputs[7]` | `classifier_weight` | float32 | `[10, 16]` |
| `inputs[8]` | `classifier_bias` | float32 | `[10]` |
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

Use `sN` for the result of step `N`. Each step takes the preceding result unless another source is specified. Write `output = s9`.

1. Apply `conv0` to `image` with a 5×5 kernel, stride 1, padding 2 and 1 group.
2. Apply ReLU.
3. Apply 2×2 max pooling to step 2 with stride 2 and padding 0.
4. Apply `conv3` to step 3 with a 5×5 kernel, stride 1, padding 2 and 1 group.
5. Apply ReLU.
6. Apply 2×2 max pooling to step 5 with stride 2 and padding 0.
7. Compute `hidden(flatten_per_sample(s6))` in row-major order.
8. Apply ReLU.
9. Apply `classifier(flatten_per_sample(s8))` in row-major order.

## CUDA implementation

Implement `void solve(const Tensor* inputs, Tensor output, cudaStream_t stream)` in `solution.cu`. Launch kernels on `stream` and leave all inputs unchanged. Shapes are per instance. For each instance `b`, read each tensor at offset `b * tensor.count` and write `output.count` elements at offset `b * output.count`. Process all `output.instances` instances independently.
