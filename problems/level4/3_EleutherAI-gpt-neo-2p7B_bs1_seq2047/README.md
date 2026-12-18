# 4/3 EleutherAI-gpt-neo-2p7B

Map token IDs to 64 vocabulary logits per position using two attention heads of width 8. This offline variant uses synthetic embeddings and weights. Input token IDs have shape [1, 64]. Apply a global causal block followed by an eight-token local causal block.

## Inputs and output

| Argument | Name | Type | Shape |
| --- | --- | --- | --- |
| `inputs[0]` | `token_ids` | int64 | `[1, 64]` |
| `inputs[1]` | `token_embedding` | float32 | `[64, 16]` |
| `inputs[2]` | `position_embedding` | float32 | `[64, 16]` |
| `inputs[3]` | `global_layer_query_weight` | float32 | `[16, 16]` |
| `inputs[4]` | `global_layer_query_bias` | float32 | `[16]` |
| `inputs[5]` | `global_layer_key_weight` | float32 | `[16, 16]` |
| `inputs[6]` | `global_layer_key_bias` | float32 | `[16]` |
| `inputs[7]` | `global_layer_value_weight` | float32 | `[16, 16]` |
| `inputs[8]` | `global_layer_value_bias` | float32 | `[16]` |
| `inputs[9]` | `global_layer_projection_weight` | float32 | `[16, 16]` |
| `inputs[10]` | `global_layer_projection_bias` | float32 | `[16]` |
| `inputs[11]` | `global_layer_up_weight` | float32 | `[32, 16]` |
| `inputs[12]` | `global_layer_up_bias` | float32 | `[32]` |
| `inputs[13]` | `global_layer_down_weight` | float32 | `[16, 32]` |
| `inputs[14]` | `global_layer_down_bias` | float32 | `[16]` |
| `inputs[15]` | `layer_query_weight` | float32 | `[16, 16]` |
| `inputs[16]` | `layer_query_bias` | float32 | `[16]` |
| `inputs[17]` | `layer_key_weight` | float32 | `[16, 16]` |
| `inputs[18]` | `layer_key_bias` | float32 | `[16]` |
| `inputs[19]` | `layer_value_weight` | float32 | `[16, 16]` |
| `inputs[20]` | `layer_value_bias` | float32 | `[16]` |
| `inputs[21]` | `layer_projection_weight` | float32 | `[16, 16]` |
| `inputs[22]` | `layer_projection_bias` | float32 | `[16]` |
| `inputs[23]` | `layer_up_weight` | float32 | `[32, 16]` |
| `inputs[24]` | `layer_up_bias` | float32 | `[32]` |
| `inputs[25]` | `layer_down_weight` | float32 | `[16, 32]` |
| `inputs[26]` | `layer_down_bias` | float32 | `[16]` |
| `inputs[27]` | `logits_weight` | float32 | `[64, 16]` |
| `inputs[28]` | `logits_bias` | float32 | `[64]` |
| `output` | `output` | float32 | `[1, 64, 64]` |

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

Use `sN` for the result of step `N`. Each step takes the preceding result unless another source is specified. Write `output = s23`.

1. Set `s1[b,p] = token_embedding[token_ids[b,p]] + position_embedding[p]`.
2. Apply layer normalization over the last axis.
3. Compute `Q = global_layer_query(s2)`, `K = global_layer_key(s2)` and `V = global_layer_value(s2)`. Split each into two heads of width 8.
4. Attend to all positions up to and including the current token.
5. Compute `global_layer_projection(s4)` with the linear formula.
6. Add `s1 + s5` elementwise.
7. Apply layer normalization over the last axis.
8. Compute `global_layer_up(s7)` with the linear formula.
9. Apply GELU.
10. Compute `global_layer_down(s9)` with the linear formula.
11. Add `s6 + s10` elementwise.
12. Apply layer normalization over the last axis.
13. Compute `Q = layer_query(s12)`, `K = layer_key(s12)` and `V = layer_value(s12)`. Split each into two heads of width 8.
14. Attend to the current token and up to seven preceding tokens.
15. Compute `layer_projection(s14)` with the linear formula.
16. Add `s11 + s15` elementwise.
17. Apply layer normalization over the last axis.
18. Compute `layer_up(s17)` with the linear formula.
19. Apply GELU.
20. Compute `layer_down(s19)` with the linear formula.
21. Add `s16 + s20` elementwise.
22. Apply layer normalization over the last axis.
23. Compute `logits(s22)` at each position. Write the raw vocabulary scores.

## CUDA implementation

Implement `void solve(const Tensor* inputs, Tensor output, cudaStream_t stream)` in `solution.cu`. Launch kernels on `stream` and leave all inputs unchanged. Shapes are per instance. For each instance `b`, read each tensor at offset `b * tensor.count` and write `output.count` elements at offset `b * output.count`. Process all `output.instances` instances independently.
