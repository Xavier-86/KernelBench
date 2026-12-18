# 2/7 Conv3d ReLU LeakyReLU GELU Sigmoid BiasAdd

Apply NCDHW cross-correlation using `conv.weight` with kernel 3×3×3, stride 1×1×1, padding 0×0×0 and dilation 1×1×1. Use 1 group. Add `conv.bias` per output channel. Apply ReLU, leaky ReLU with negative slope 0.01, GELU and sigmoid in order. Add `bias` per channel.

Use `GELU(v) = 0.5 * v * (1 + erf(v / sqrt(2)))`.

## Inputs and output

| Argument | Name | Type | Shape |
| --- | --- | --- | --- |
| `inputs[0]` | `x` | float32 | `[2, 8, 12, 12, 12]` |
| `inputs[1]` | `bias` | float32 | `[32, 1, 1, 1]` |
| `inputs[2]` | `conv.weight` | float32 | `[32, 8, 3, 3, 3]` |
| `inputs[3]` | `conv.bias` | float32 | `[32]` |
| `output` | `output` | float32 | `[2, 32, 10, 10, 10]` |

## CUDA implementation

Implement `void solve(const Tensor* inputs, Tensor output, cudaStream_t stream)` in `solution.cu`. Launch kernels on `stream` and leave all inputs unchanged. Shapes are per instance. For each instance `b`, read each tensor at offset `b * tensor.count` and write `output.count` elements at offset `b * output.count`. Process all `output.instances` instances independently.
