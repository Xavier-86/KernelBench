# 3/34 VanillaRNNHidden

Compute the forward pass below for each instance and write the result of the last step to `output`.

## Inputs and output

| Argument | Name | Type | Shape |
| --- | --- | --- | --- |
| `inputs[0]` | `sequence` | float32 | `[8, 2, 8]` |
| `inputs[1]` | `initial_hidden` | float32 | `[1, 2, 8]` |
| `inputs[2]` | `weight_ih` | float32 | `[1, 8, 8]` |
| `inputs[3]` | `weight_hh` | float32 | `[1, 8, 8]` |
| `inputs[4]` | `bias_ih` | float32 | `[1, 8]` |
| `inputs[5]` | `bias_hh` | float32 | `[1, 8]` |
| `inputs[6]` | `readout_weight` | float32 | `[4, 8]` |
| `inputs[7]` | `readout_bias` | float32 | `[4]` |
| `output` | `output` | float32 | `[8, 2, 4]` |

## Formula and calculation

For each batch entry `b` and direction `d`, initialize `h = initial_hidden[d,b]`. Process direction 0 from the first time step to the last.

At each time step `t`, update all eight hidden components together.

```text
a = sequence[t,b] @ weight_ih[d]^T + bias_ih[d]
u = h @ weight_hh[d]^T + bias_hh[d]
h = tanh(a + u)
H[t,b,d] = h
```

Write the required result using the original time indices.

```text
output[t,b] = H[t,b,0] @ readout_weight^T + readout_bias
```

## CUDA implementation

Implement `void solve(const Tensor* inputs, Tensor output, cudaStream_t stream)` in `solution.cu`. Launch kernels on `stream` and leave all inputs unchanged. Shapes are per instance. For each instance `b`, read each tensor at offset `b * tensor.count` and write `output.count` elements at offset `b * output.count`. Process all `output.instances` instances independently.
