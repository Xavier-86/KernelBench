# 3/41 GRUBidirectional

Compute the forward pass below for each instance and write the result of the last step to `output`.

## Inputs and output

| Argument | Name | Type | Shape |
| --- | --- | --- | --- |
| `inputs[0]` | `sequence` | float32 | `[8, 2, 8]` |
| `inputs[1]` | `initial_hidden` | float32 | `[2, 2, 8]` |
| `inputs[2]` | `weight_ih` | float32 | `[2, 24, 8]` |
| `inputs[3]` | `weight_hh` | float32 | `[2, 24, 8]` |
| `inputs[4]` | `bias_ih` | float32 | `[2, 24]` |
| `inputs[5]` | `bias_hh` | float32 | `[2, 24]` |
| `output` | `output` | float32 | `[8, 2, 16]` |

## Formula and calculation

For each batch entry `b` and direction `d`, initialize `h = initial_hidden[d,b]`. Process direction 0 from the first time step to the last. Process direction 1 from the last time step to the first. Use `sigmoid(v) = 1 / (1 + exp(-v))` elementwise.

At each time step `t`, update all eight hidden components together.

```text
a = sequence[t,b] @ weight_ih[d]^T + bias_ih[d]
u = h @ weight_hh[d]^T + bias_hh[d]
(ar, az, an) = split_into_three_equal_blocks(a)
(ur, uz, un) = split_into_three_equal_blocks(u)
r = sigmoid(ar + ur)
z = sigmoid(az + uz)
n = tanh(an + r * un)
h = z * h + (1 - z) * n
H[t,b,d] = h
```

Write the required result using the original time indices.

```text
output[t,b] = concat(H[t,b,0], H[t,b,1])
```

## CUDA implementation

Implement `void solve(const Tensor* inputs, Tensor output, cudaStream_t stream)` in `solution.cu`. Launch kernels on `stream` and leave all inputs unchanged. Shapes are per instance. For each instance `b`, read each tensor at offset `b * tensor.count` and write `output.count` elements at offset `b * output.count`. Process all `output.instances` instances independently.
