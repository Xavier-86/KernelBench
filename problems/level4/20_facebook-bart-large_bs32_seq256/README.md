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

## Forward pass

For each linear layer, compute `x @ weightᵀ + bias` using the matching parameters. For each attention head, apply softmax to the allowed key scores in `Q @ Kᵀ / sqrt(8)`, multiply by `V` and concatenate the heads before projection.

1. Sum the token and position embeddings.
2. Apply layer normalization over the last axis with epsilon 1e-5.
3. Project queries, keys and values into two heads of width 8.
4. Compute full attention using scaled query-key products.
5. Compute `encoder_projection`.
6. Add the residual connection.
7. Apply layer normalization over the last axis with epsilon 1e-5.
8. Compute `encoder_up`.
9. Apply GELU.
10. Compute `encoder_down`.
11. Add the residual connection.
12. Rotate token IDs one place to the right and add positional embeddings.
13. Apply layer normalization over the last axis with epsilon 1e-5.
14. Project queries, keys and values into two heads of width 8.
15. Attend to all positions up to and including the current token.
16. Compute `decoder_projection`.
17. Add the residual connection.
18. Apply layer normalization over the last axis with epsilon 1e-5.
19. Project queries from step 18 and keys and values from the encoder output in step 11 into two heads of width 8.
20. Compute full attention using scaled query-key products.
21. Compute `cross_projection`.
22. Add the residual connection.
23. Apply layer normalization over the last axis with epsilon 1e-5.
24. Compute `decoder_up`.
25. Apply GELU.
26. Compute `decoder_down`.
27. Add the residual connection.
28. Apply layer normalization over the last axis with epsilon 1e-5.
29. Project each position to the vocabulary with the logits weight and bias.

## CUDA implementation

Implement `void solve(const Tensor* inputs, Tensor output, cudaStream_t stream)` in `solution.cu`. Launch kernels on `stream` and leave all inputs unchanged. Shapes are per instance. For each instance `b`, read each tensor at offset `b * tensor.count` and write `output.count` elements at offset `b * output.count`. Process all `output.instances` instances independently.
