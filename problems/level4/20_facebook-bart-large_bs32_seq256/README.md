# 4/20 facebook-bart-large

Map token IDs to 64 vocabulary logits per position using two attention heads of width 8. This offline variant uses synthetic embeddings and weights. Input token IDs have shape [2, 24]. Encode the input, rotate the decoder sequence by one token, then apply masked self-attention and cross-attention over encoder states.

## Inputs and output

| Argument | Name | Type | Shape |
| --- | --- | --- | --- |
| `inputs[0]` | `token_ids` | int64 | `[2, 24]` |
| `inputs[1]` | `token_embedding` | float32 | `[64, 16]` |
| `inputs[2]` | `position_embedding` | float32 | `[24, 16]` |
| `inputs[3]` | `encoder_query_weight` | float32 | `[16, 16]` |
| `inputs[4]` | `encoder_query_bias` | float32 | `[16]` |
| `inputs[5]` | `encoder_key_weight` | float32 | `[16, 16]` |
| `inputs[6]` | `encoder_key_bias` | float32 | `[16]` |
| `inputs[7]` | `encoder_value_weight` | float32 | `[16, 16]` |
| `inputs[8]` | `encoder_value_bias` | float32 | `[16]` |
| `inputs[9]` | `encoder_projection_weight` | float32 | `[16, 16]` |
| `inputs[10]` | `encoder_projection_bias` | float32 | `[16]` |
| `inputs[11]` | `encoder_up_weight` | float32 | `[32, 16]` |
| `inputs[12]` | `encoder_up_bias` | float32 | `[32]` |
| `inputs[13]` | `encoder_down_weight` | float32 | `[16, 32]` |
| `inputs[14]` | `encoder_down_bias` | float32 | `[16]` |
| `inputs[15]` | `decoder_query_weight` | float32 | `[16, 16]` |
| `inputs[16]` | `decoder_query_bias` | float32 | `[16]` |
| `inputs[17]` | `decoder_key_weight` | float32 | `[16, 16]` |
| `inputs[18]` | `decoder_key_bias` | float32 | `[16]` |
| `inputs[19]` | `decoder_value_weight` | float32 | `[16, 16]` |
| `inputs[20]` | `decoder_value_bias` | float32 | `[16]` |
| `inputs[21]` | `decoder_projection_weight` | float32 | `[16, 16]` |
| `inputs[22]` | `decoder_projection_bias` | float32 | `[16]` |
| `inputs[23]` | `cross_query_weight` | float32 | `[16, 16]` |
| `inputs[24]` | `cross_query_bias` | float32 | `[16]` |
| `inputs[25]` | `cross_key_weight` | float32 | `[16, 16]` |
| `inputs[26]` | `cross_key_bias` | float32 | `[16]` |
| `inputs[27]` | `cross_value_weight` | float32 | `[16, 16]` |
| `inputs[28]` | `cross_value_bias` | float32 | `[16]` |
| `inputs[29]` | `cross_projection_weight` | float32 | `[16, 16]` |
| `inputs[30]` | `cross_projection_bias` | float32 | `[16]` |
| `inputs[31]` | `decoder_up_weight` | float32 | `[32, 16]` |
| `inputs[32]` | `decoder_up_bias` | float32 | `[32]` |
| `inputs[33]` | `decoder_down_weight` | float32 | `[16, 32]` |
| `inputs[34]` | `decoder_down_bias` | float32 | `[16]` |
| `inputs[35]` | `logits_weight` | float32 | `[64, 16]` |
| `inputs[36]` | `logits_bias` | float32 | `[64]` |
| `output` | `output` | float32 | `[2, 24, 64]` |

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

Use `sN` for the result of step `N`. Each step takes the preceding result unless another source is specified. Write `output = s29`.

1. Set `s1[b,p] = token_embedding[token_ids[b,p]] + position_embedding[p]`.
2. Apply layer normalization over the last axis.
3. Compute `Q = encoder_query(s2)`, `K = encoder_key(s2)` and `V = encoder_value(s2)`. Split each into two heads of width 8.
4. Compute attention using every key in the sequence.
5. Compute `encoder_projection(s4)` with the linear formula.
6. Add `s1 + s5` elementwise.
7. Apply layer normalization over the last axis.
8. Compute `encoder_up(s7)` with the linear formula.
9. Apply GELU.
10. Compute `encoder_down(s9)` with the linear formula.
11. Add `s6 + s10` elementwise.
12. Rotate the IDs right by one position. Use `token_embedding[token_ids[b,(p-1+T) % T]] + position_embedding[p]` for sequence length `T`.
13. Apply layer normalization over the last axis.
14. Compute `Q = decoder_query(s13)`, `K = decoder_key(s13)` and `V = decoder_value(s13)`. Split each into two heads of width 8.
15. Attend to all positions up to and including the current token.
16. Compute `decoder_projection(s15)` with the linear formula.
17. Add `s12 + s16` elementwise.
18. Apply layer normalization over the last axis.
19. Compute `Q = cross_query(s18)`, `K = cross_key(s11)` and `V = cross_value(s11)`. Split each into two heads of width 8.
20. Compute attention using every key in the sequence.
21. Compute `cross_projection(s20)` with the linear formula.
22. Add `s17 + s21` elementwise.
23. Apply layer normalization over the last axis.
24. Compute `decoder_up(s23)` with the linear formula.
25. Apply GELU.
26. Compute `decoder_down(s25)` with the linear formula.
27. Add `s22 + s26` elementwise.
28. Apply layer normalization over the last axis.
29. Compute `logits(s28)` at each position. Write the raw vocabulary scores.

## CUDA implementation

Implement `void solve(const Tensor* inputs, Tensor output, cudaStream_t stream)` in `solution.cu`. Launch kernels on `stream` and leave all inputs unchanged. Shapes are per instance. For each instance `b`, read each tensor at offset `b * tensor.count` and write `output.count` elements at offset `b * output.count`. Process all `output.instances` instances independently.
