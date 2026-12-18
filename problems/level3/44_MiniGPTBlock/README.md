# 3/44 MiniGPTBlock

Compute the forward pass below for each instance and write the result of the last step to `output`.

## Inputs and output

| Argument | Name | Type | Shape |
| --- | --- | --- | --- |
| `inputs[0]` | `tokens` | float32 | `[2, 16, 16]` |
| `inputs[1]` | `gpt_query_weight` | float32 | `[16, 16]` |
| `inputs[2]` | `gpt_query_bias` | float32 | `[16]` |
| `inputs[3]` | `gpt_key_weight` | float32 | `[16, 16]` |
| `inputs[4]` | `gpt_key_bias` | float32 | `[16]` |
| `inputs[5]` | `gpt_value_weight` | float32 | `[16, 16]` |
| `inputs[6]` | `gpt_value_bias` | float32 | `[16]` |
| `inputs[7]` | `gpt_projection_weight` | float32 | `[16, 16]` |
| `inputs[8]` | `gpt_projection_bias` | float32 | `[16]` |
| `inputs[9]` | `gpt_up_weight` | float32 | `[32, 16]` |
| `inputs[10]` | `gpt_up_bias` | float32 | `[32]` |
| `inputs[11]` | `gpt_down_weight` | float32 | `[16, 32]` |
| `inputs[12]` | `gpt_down_bias` | float32 | `[16]` |
| `output` | `output` | float32 | `[2, 16, 16]` |

## Formula and calculation

For each linear layer, use the weight and bias with the corresponding name. Apply the transform to each row independently.

For each head and query position `p`, use the keys allowed by the attention step. Concatenate the two head outputs along the feature axis before the projection.

```text
linear(x)[j] = bias[j] + sum_k x[k] * weight[j,k]
GELU(x) = 0.5 * x * (1 + erf(x / sqrt(2)))
LayerNorm(x) = (x - mean(x)) / sqrt(mean((x - mean(x))^2) + 1e-5)
score[p,j] = sum_k Q[p,k] * K[j,k] / sqrt(8)
m = max_j score[p,j]
a[p,j] = exp(score[p,j] - m) / sum_l exp(score[p,l] - m)
head[p,d] = sum_j a[p,j] * V[j,d]
```

## Forward pass

Use `sN` for the result of step `N`. Each step takes the preceding result unless another source is specified. Write `output = s10`.

1. Apply layer normalization over the last axis.
2. Compute `Q = gpt_query(s1)`, `K = gpt_key(s1)` and `V = gpt_value(s1)`. Split each into two heads of width 8.
3. Attend to all positions up to and including the current token.
4. Compute `gpt_projection(s3)` with the linear formula.
5. Add `tokens + s4` elementwise.
6. Apply layer normalization over the last axis.
7. Compute `gpt_up(s6)` with the linear formula.
8. Apply GELU.
9. Compute `gpt_down(s8)` with the linear formula.
10. Add `s5 + s9` elementwise.

## CUDA implementation

Implement `void solve(const Tensor* inputs, Tensor output, cudaStream_t stream)` in `solution.cu`. Launch kernels on `stream` and leave all inputs unchanged. Shapes are per instance. For each instance `b`, read each tensor at offset `b * tensor.count` and write `output.count` elements at offset `b * output.count`. Process all `output.instances` instances independently.
