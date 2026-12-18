# 3/38 LSTMBidirectional

Compute the forward pass below for each instance and write the result of the last step to `output`.

## Inputs and output

| Argument | Name | Type | Shape |
| --- | --- | --- | --- |
| `inputs[0]` | `sequence` | float32 | `[8, 2, 8]` |
| `inputs[1]` | `initial_hidden` | float32 | `[2, 2, 8]` |
| `inputs[2]` | `initial_cell` | float32 | `[2, 2, 8]` |
| `inputs[3]` | `weight_ih` | float32 | `[2, 32, 8]` |
| `inputs[4]` | `weight_hh` | float32 | `[2, 32, 8]` |
| `inputs[5]` | `bias_ih` | float32 | `[2, 32]` |
| `inputs[6]` | `bias_hh` | float32 | `[2, 32]` |
| `inputs[7]` | `readout_weight` | float32 | `[4, 16]` |
| `inputs[8]` | `readout_bias` | float32 | `[4]` |
| `output` | `output` | float32 | `[2, 4]` |

## Formula and calculation

For each batch entry `b` and direction `d`, initialize `h = initial_hidden[d,b]`. Initialize `c = initial_cell[d,b]` as well. Process direction 0 from the first time step to the last. Process direction 1 from the last time step to the first. Use `sigmoid(v) = 1 / (1 + exp(-v))` elementwise.

At each time step `t`, update all eight hidden components together.

```text
a = sequence[t,b] @ weight_ih[d]^T + bias_ih[d]
u = h @ weight_hh[d]^T + bias_hh[d]
(i, f, g, o) = split_into_four_equal_blocks(a + u)
c = sigmoid(f) * c + sigmoid(i) * tanh(g)
h = sigmoid(o) * tanh(c)
H[t,b,d] = h
```

Write the required result using the original time indices.

```text
v = concat(H[7,b,0], H[7,b,1])
output[b] = v @ readout_weight^T + readout_bias
```

## CUDA implementation

Implement `void solve(const Tensor* inputs, Tensor output, cudaStream_t stream)` in `solution.cu`. Launch kernels on `stream` and leave all inputs unchanged. Shapes are per instance. For each instance `b`, read each tensor at offset `b * tensor.count` and write `output.count` elements at offset `b * output.count`. Process all `output.instances` instances independently.
