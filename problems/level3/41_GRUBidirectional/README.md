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

## Forward pass

Process the sequence in time order using the supplied initial state. Run the second direction in reverse time order. Concatenate forward and reverse features at matching positions for sequence outputs. At each step compute `a = x @ weight_ihᵀ + bias_ih` and `b = h @ weight_hhᵀ + bias_hh` for the current direction.

1. Split each transform into reset, update and candidate blocks. Compute `r = sigmoid(a_r + b_r)`, `z = sigmoid(a_z + b_z)` and `n = tanh(a_n + r * b_n)`. Update `h = z * h + (1 - z) * n`.
2. Write the hidden features at every sequence position.

## CUDA implementation

Implement `void solve(const Tensor* inputs, Tensor output, cudaStream_t stream)` in `solution.cu`. Launch kernels on `stream` and leave all inputs unchanged. Shapes are per instance. For each instance `b`, read each tensor at offset `b * tensor.count` and write `output.count` elements at offset `b * output.count`. Process all `output.instances` instances independently.
