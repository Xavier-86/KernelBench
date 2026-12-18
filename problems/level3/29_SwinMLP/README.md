# 3/29 SwinMLP

Compute the forward pass below for each instance and write the result of the last step to `output`.

## Inputs and output

| Argument | Name | Type | Shape |
| --- | --- | --- | --- |
| `inputs[0]` | `image` | float32 | `[2, 3, 16, 16]` |
| `inputs[1]` | `conv0_weight` | float32 | `[16, 3, 4, 4]` |
| `inputs[2]` | `conv0_bias` | float32 | `[16]` |
| `inputs[3]` | `spatial_weight` | float32 | `[4, 4]` |
| `inputs[4]` | `spatial_bias` | float32 | `[4]` |
| `inputs[5]` | `up_weight` | float32 | `[32, 16]` |
| `inputs[6]` | `up_bias` | float32 | `[32]` |
| `inputs[7]` | `down_weight` | float32 | `[16, 32]` |
| `inputs[8]` | `down_bias` | float32 | `[16]` |
| `inputs[9]` | `classifier_weight` | float32 | `[10, 16]` |
| `inputs[10]` | `classifier_bias` | float32 | `[10]` |
| `output` | `output` | float32 | `[2, 10]` |

## Formula and calculation

Use NCHW order. For a convolution with `G` groups, stride `s` and padding `P`, let `C` and `O` be the input and output channel counts. Sum over local channels `j` from 0 to `C/G - 1` and all kernel offsets `t`. Treat out-of-bounds inputs as zero.

For each linear layer, use the weight and bias with the corresponding name. Apply the transform to each row independently.

```text
g = floor(o / (O/G))
c = g * (C/G) + j
conv(x)[b,o,p] = bias[o] + sum_(j,t) weight[o,j,t] * x[b,c,s*p + t - P]
linear(x)[j] = bias[j] + sum_k x[k] * weight[j,k]
GELU(x) = 0.5 * x * (1 + erf(x / sqrt(2)))
LayerNorm(x) = (x - mean(x)) / sqrt(mean((x - mean(x))^2) + 1e-5)
```

## Forward pass

Use `sN` for the result of step `N`. Each step takes the preceding result unless another source is specified. Write `output = s13`.

1. Apply `conv0` to `image` with a 4×4 kernel, stride 4, padding 0 and 1 group.
2. Flatten the patch grid in row-major order and set `tokens[b,4*h+w,c] = patches[b,c,h,w]`.
3. Group consecutive tokens in fours and transpose each 4×16 block to 16×4.
4. Apply the `spatial` linear layer to each row of four values.
5. Transpose each block back to 4×16.
6. Add `s2 + s5` elementwise.
7. Apply layer normalization over the last axis.
8. Compute `up(s7)` with the linear formula.
9. Apply GELU.
10. Compute `down(s9)` with the linear formula.
11. Add `s6 + s10` elementwise.
12. Average the 16 patch tokens separately for each sample and feature.
13. Compute `classifier(s12)` for each sample.

## CUDA implementation

Implement `void solve(const Tensor* inputs, Tensor output, cudaStream_t stream)` in `solution.cu`. Launch kernels on `stream` and leave all inputs unchanged. Shapes are per instance. For each instance `b`, read each tensor at offset `b * tensor.count` and write `output.count` elements at offset `b * output.count`. Process all `output.instances` instances independently.
