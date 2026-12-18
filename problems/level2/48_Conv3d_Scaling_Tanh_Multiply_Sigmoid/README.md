# 2/48 Conv3d Scaling Tanh Multiply Sigmoid

Apply NCDHW cross-correlation using `conv.weight` with kernel 3×3×3, stride 1×1×1, padding 0×0×0 and dilation 1×1×1. Use 1 group. Add `conv.bias` per output channel. Multiply by `scaling_factor`, apply tanh, multiply by `bias` and apply sigmoid. Both multipliers act per channel.

## Inputs and output

| Argument | Name | Type | Shape |
| --- | --- | --- | --- |
| `inputs[0]` | `x` | float32 | `[2, 3, 12, 12, 12]` |
| `inputs[1]` | `scaling_factor` | float32 | `[16, 1, 1, 1]` |
| `inputs[2]` | `bias` | float32 | `[16, 1, 1, 1]` |
| `inputs[3]` | `conv.weight` | float32 | `[16, 3, 3, 3, 3]` |
| `inputs[4]` | `conv.bias` | float32 | `[16]` |
| `output` | `output` | float32 | `[2, 16, 10, 10, 10]` |

## CUDA implementation

Implement `void solve(const Tensor* inputs, Tensor output, cudaStream_t stream)` in `solution.cu`. Launch kernels on `stream` and leave all inputs unchanged. Shapes are per instance. For each instance `b`, read each tensor at offset `b * tensor.count` and write `output.count` elements at offset `b * output.count`. Process all `output.instances` instances independently.
