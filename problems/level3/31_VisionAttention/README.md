# 3/31 VisionAttention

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
| `output` | `output` | float32 | `[2, 16, 16]` |

## Formula and calculation

Use NCHW order. For a convolution with `G` groups, stride `s` and padding `P`, let `C` and `O` be the input and output channel counts. Sum over local channels `j` from 0 to `C/G - 1` and all kernel offsets `t`. Treat out-of-bounds inputs as zero.

For each linear layer, use the weight and bias with the corresponding name. Apply the transform to each row independently.

For each head and query position `p`, use the keys allowed by the attention step. Concatenate the two head outputs along the feature axis before the projection.

```text
g = floor(o / (O/G))
c = g * (C/G) + j
conv(x)[b,o,p] = bias[o] + sum_(j,t) weight[o,j,t] * x[b,c,s*p + t - P]
linear(x)[j] = bias[j] + sum_k x[k] * weight[j,k]
score[p,j] = sum_k Q[p,k] * K[j,k] / sqrt(8)
m = max_j score[p,j]
a[p,j] = exp(score[p,j] - m) / sum_l exp(score[p,l] - m)
head[p,d] = sum_j a[p,j] * V[j,d]
```

## Forward pass

Use `sN` for the result of step `N`. Each step takes the preceding result unless another source is specified. Write `output = s6`.

1. Apply `conv0` to `image` with a 4×4 kernel, stride 4, padding 0 and 1 group.
2. Flatten the patch grid in row-major order and set `tokens[b,4*h+w,c] = patches[b,c,h,w]`.
3. Compute `Q = vision_query(s2)`, `K = vision_key(s2)` and `V = vision_value(s2)`. Split each into two heads of width 8.
4. Compute attention using every key in the sequence.
5. Compute `vision_projection(s4)` with the linear formula.
6. Add `s2 + s5` elementwise.

## CUDA implementation

Implement `void solve(const Tensor* inputs, Tensor output, cudaStream_t stream)` in `solution.cu`. Launch kernels on `stream` and leave all inputs unchanged. Shapes are per instance. For each instance `b`, read each tensor at offset `b * tensor.count` and write `output.count` elements at offset `b * output.count`. Process all `output.instances` instances independently.
