# 2/35 Conv2d Subtract HardSwish MaxPool Mish

Apply NCHW cross-correlation using `conv.weight` with kernel 3×3, stride 1×1, padding 0×0 and dilation 1×1. Use 1 group. Add `conv.bias` per output channel. Subtract 0.5 and apply HardSwish. Apply max pooling per sample and channel with kernel 2×2, stride 2×2, padding 0×0 and dilation 1×1. Apply Mish.

Use `Mish(v) = v * tanh(log(1 + exp(v)))`. Use `HardSwish(v) = v * clamp((v + 3) / 6, 0, 1)`.

## Inputs and output

| Argument | Name | Type | Shape |
| --- | --- | --- | --- |
| `inputs[0]` | `x` | float32 | `[2, 64, 12, 12]` |
| `inputs[1]` | `conv.weight` | float32 | `[128, 64, 3, 3]` |
| `inputs[2]` | `conv.bias` | float32 | `[128]` |
| `output` | `output` | float32 | `[2, 128, 5, 5]` |

## CUDA implementation

Implement `void solve(const Tensor* inputs, Tensor output, cudaStream_t stream)` in `solution.cu`. Launch kernels on `stream` and leave all inputs unchanged. Shapes are per instance. For each instance `b`, read each tensor at offset `b * tensor.count` and write `output.count` elements at offset `b * output.count`. Process all `output.instances` instances independently.
