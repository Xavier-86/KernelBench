# 3/30 SwinTransformerV2

Compute the forward pass below for each instance and write the result of the last step to `output`.

## Inputs and output

| Argument | Name | Type | Shape |
| --- | --- | --- | --- |
| `inputs[0]` | `image` | float32 | `[2, 3, 16, 16]` |
| `inputs[1]` | `conv0_weight` | float32 | `[16, 3, 4, 4]` |
| `inputs[2]` | `conv0_bias` | float32 | `[16]` |
| `inputs[3]` | `vision_query_weight` | float32 | `[16, 16]` |
| `inputs[4]` | `vision_query_bias` | float32 | `[16]` |
| `inputs[5]` | `vision_key_weight` | float32 | `[16, 16]` |
| `inputs[6]` | `vision_key_bias` | float32 | `[16]` |
| `inputs[7]` | `vision_value_weight` | float32 | `[16, 16]` |
| `inputs[8]` | `vision_value_bias` | float32 | `[16]` |
| `inputs[9]` | `vision_projection_weight` | float32 | `[16, 16]` |
| `inputs[10]` | `vision_projection_bias` | float32 | `[16]` |
| `inputs[11]` | `vision_up_weight` | float32 | `[32, 16]` |
| `inputs[12]` | `vision_up_bias` | float32 | `[32]` |
| `inputs[13]` | `vision_down_weight` | float32 | `[16, 32]` |
| `inputs[14]` | `vision_down_bias` | float32 | `[16]` |
| `inputs[15]` | `shifted_query_weight` | float32 | `[16, 16]` |
| `inputs[16]` | `shifted_query_bias` | float32 | `[16]` |
| `inputs[17]` | `shifted_key_weight` | float32 | `[16, 16]` |
| `inputs[18]` | `shifted_key_bias` | float32 | `[16]` |
| `inputs[19]` | `shifted_value_weight` | float32 | `[16, 16]` |
| `inputs[20]` | `shifted_value_bias` | float32 | `[16]` |
| `inputs[21]` | `shifted_projection_weight` | float32 | `[16, 16]` |
| `inputs[22]` | `shifted_projection_bias` | float32 | `[16]` |
| `inputs[23]` | `shifted_up_weight` | float32 | `[32, 16]` |
| `inputs[24]` | `shifted_up_bias` | float32 | `[32]` |
| `inputs[25]` | `shifted_down_weight` | float32 | `[16, 32]` |
| `inputs[26]` | `shifted_down_bias` | float32 | `[16]` |
| `inputs[27]` | `classifier_weight` | float32 | `[10, 16]` |
| `inputs[28]` | `classifier_bias` | float32 | `[10]` |
| `output` | `output` | float32 | `[2, 10]` |

## Formula and calculation

Use NCHW order. For a convolution with `G` groups, stride `s` and padding `P`, let `C` and `O` be the input and output channel counts. Sum over local channels `j` from 0 to `C/G - 1` and all kernel offsets `t`. Treat out-of-bounds inputs as zero.

For each linear layer, use the weight and bias with the corresponding name. Apply the transform to each row independently.

For each head and query position `p`, use the keys allowed by the attention step. Concatenate the two head outputs along the feature axis before the projection.

```text
g = floor(o / (O/G))
c = g * (C/G) + j
conv(x)[b,o,p] = bias[o] + sum_(j,t) weight[o,j,t] * x[b,c,s*p + t - P]
linear(x)[j] = bias[j] + sum_k x[k] * weight[j,k]
GELU(x) = 0.5 * x * (1 + erf(x / sqrt(2)))
LayerNorm(x) = (x - mean(x)) / sqrt(mean((x - mean(x))^2) + 1e-5)
score[p,j] = sum_k Q[p,k] * K[j,k] / sqrt(8)
m = max_j score[p,j]
a[p,j] = exp(score[p,j] - m) / sum_l exp(score[p,l] - m)
head[p,d] = sum_j a[p,j] * V[j,d]
```

## Forward pass

Use `sN` for the result of step `N`. Each step takes the preceding result unless another source is specified. Write `output = s25`.

1. Apply `conv0` to `image` with a 4×4 kernel, stride 4, padding 0 and 1 group.
2. Flatten the patch grid in row-major order and set `tokens[b,4*h+w,c] = patches[b,c,h,w]`.
3. Apply layer normalization over the last axis.
4. Compute `Q = vision_query(s3)`, `K = vision_key(s3)` and `V = vision_value(s3)`. Split each into two heads of width 8.
5. Use full attention within each consecutive group of four tokens.
6. Compute `vision_projection(s5)` with the linear formula.
7. Add `s2 + s6` elementwise.
8. Apply layer normalization over the last axis.
9. Compute `vision_up(s8)` with the linear formula.
10. Apply GELU.
11. Compute `vision_down(s10)` with the linear formula.
12. Add `s7 + s11` elementwise.
13. Rotate the 16 tokens left by two positions. Token `p` takes its value from `(p + 2) % 16`.
14. Apply layer normalization over the last axis.
15. Compute `Q = shifted_query(s14)`, `K = shifted_key(s14)` and `V = shifted_value(s14)`. Split each into two heads of width 8.
16. Use full attention within each consecutive group of four tokens.
17. Compute `shifted_projection(s16)` with the linear formula.
18. Add `s13 + s17` elementwise.
19. Apply layer normalization over the last axis.
20. Compute `shifted_up(s19)` with the linear formula.
21. Apply GELU.
22. Compute `shifted_down(s21)` with the linear formula.
23. Add `s18 + s22` elementwise.
24. Average the 16 patch tokens separately for each sample and feature.
25. Compute `classifier(s24)` for each sample.

## CUDA implementation

Implement `void solve(const Tensor* inputs, Tensor output, cudaStream_t stream)` in `solution.cu`. Launch kernels on `stream` and leave all inputs unchanged. Shapes are per instance. For each instance `b`, read each tensor at offset `b * tensor.count` and write `output.count` elements at offset `b * output.count`. Process all `output.instances` instances independently.
