# 3/48 Mamba2ReturnY

Compute the forward pass below for each instance and write the result of the last step to `output`.

## Inputs and output

| Argument | Name | Type | Shape |
| --- | --- | --- | --- |
| `inputs[0]` | `signal` | float32 | `[2, 16, 2, 4]` |
| `inputs[1]` | `decay` | float32 | `[2, 16, 2]` |
| `inputs[2]` | `input_map` | float32 | `[2, 16, 2, 4]` |
| `inputs[3]` | `output_map` | float32 | `[2, 16, 2, 4]` |
| `output` | `output` | float32 | `[2, 16, 2, 4]` |

## Forward pass

1. For each sample and head, initialize a 4×4 state matrix to zero. At each time step update `S = exp(decay) * S + outer(signal, input_map)`.
2. Write `S @ output_map` at each time step using the updated state.

## CUDA implementation

Implement `void solve(const Tensor* inputs, Tensor output, cudaStream_t stream)` in `solution.cu`. Launch kernels on `stream` and leave all inputs unchanged. Shapes are per instance. For each instance `b`, read each tensor at offset `b * tensor.count` and write `output.count` elements at offset `b * output.count`. Process all `output.instances` instances independently.
