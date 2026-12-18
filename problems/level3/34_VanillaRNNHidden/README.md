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

## Forward pass

For each linear layer, compute `x @ weightᵀ + bias` using the matching parameters.

Process the sequence in time order using the supplied initial state.

1. Apply the input and hidden affine transforms and take tanh.
2. Apply the readout weight and bias.

## CUDA implementation

Implement `void solve(const Tensor* inputs, Tensor output, cudaStream_t stream)` in `solution.cu`. Launch kernels on `stream` and leave all inputs unchanged. Shapes are per instance. For each instance `b`, read each tensor at offset `b * tensor.count` and write `output.count` elements at offset `b * output.count`. Process all `output.instances` instances independently.
