# 3/50 ReLUSelfAttention

Compute the forward pass below for each instance and write the result of the last step to `output`.

## Inputs and output

| Argument | Name | Type | Shape |
| --- | --- | --- | --- |
| `inputs[0]` | `tokens` | float32 | `[2, 16, 16]` |
| `inputs[1]` | `self_query_weight` | float32 | `[16, 16]` |
| `inputs[2]` | `self_query_bias` | float32 | `[16]` |
| `inputs[3]` | `self_key_weight` | float32 | `[16, 16]` |
| `inputs[4]` | `self_key_bias` | float32 | `[16]` |
| `inputs[5]` | `self_value_weight` | float32 | `[16, 16]` |
| `inputs[6]` | `self_value_bias` | float32 | `[16]` |
| `inputs[7]` | `self_projection_weight` | float32 | `[16, 16]` |
| `inputs[8]` | `self_projection_bias` | float32 | `[16]` |
| `output` | `output` | float32 | `[2, 16, 16]` |

## Formula and calculation

For each linear layer, use the weight and bias with the corresponding name. Apply the transform to each row independently.

For each head and query position `p`, use the keys allowed by the attention step. Concatenate the two head outputs along the feature axis before the projection.

```text
linear(x)[j] = bias[j] + sum_k x[k] * weight[j,k]
score[p,j] = sum_k Q[p,k] * K[j,k] / sqrt(8)
a[p,j] = max(0, score[p,j]) if j <= p, otherwise 0
head[p,d] = sum_j a[p,j] * V[j,d]
```

## Forward pass

Use `sN` for the result of step `N`. Each step takes the preceding result unless another source is specified. Write `output = s3`.

1. Compute `Q = self_query(tokens)`, `K = self_key(tokens)` and `V = self_value(tokens)`. Split each into two heads of width 8.
2. Attend to all positions up to and including the current token. Leave the ReLU weights unnormalized.
3. Compute `self_projection(s2)` with the linear formula.

## CUDA implementation

Implement `void solve(const Tensor* inputs, Tensor output, cudaStream_t stream)` in `solution.cu`. Launch kernels on `stream` and leave all inputs unchanged. Shapes are per instance. For each instance `b`, read each tensor at offset `b * tensor.count` and write `output.count` elements at offset `b * output.count`. Process all `output.instances` instances independently.
