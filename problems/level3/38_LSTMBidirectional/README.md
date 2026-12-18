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

## Forward pass

For each linear layer, compute `x @ weightᵀ + bias` using the matching parameters.

Process the sequence in time order using the supplied initial state. Run the second direction in reverse time order. Concatenate forward and reverse features at matching positions for sequence outputs. At each step compute `a = x @ weight_ihᵀ + bias_ih` and `b = h @ weight_hhᵀ + bias_hh` for the current direction.

1. Split `a + b` into input, forget, candidate and output blocks. Apply sigmoid to the gates and tanh to the candidate. Update `c = forget * c + input * candidate`, then `h = output_gate * tanh(c)`.
2. Select the last sequence position.
3. Apply the readout weight and bias.

## CUDA implementation

Implement `void solve(const Tensor* inputs, Tensor output, cudaStream_t stream)` in `solution.cu`. Launch kernels on `stream` and leave all inputs unchanged. Shapes are per instance. For each instance `b`, read each tensor at offset `b * tensor.count` and write `output.count` elements at offset `b * output.count`. Process all `output.instances` instances independently.
