# 1/74 Transposed 1D convolution

Apply NCW transposed convolution using `conv1d_transpose.weight` with kernel 5, stride 1, padding 0 and dilation 3. Use 1 group. Set output padding to 0.

## Inputs and output

| Argument | Name | Type | Shape |
| --- | --- | --- | --- |
| `inputs[0]` | `x` | float32 | `[2, 8, 257]` |
| `inputs[1]` | `conv1d_transpose.weight` | float32 | `[8, 8, 5]` |
| `output` | `output` | float32 | `[2, 8, 269]` |

## CUDA implementation

Implement `void solve(const Tensor* inputs, Tensor output, cudaStream_t stream)` in `solution.cu`. Launch kernels on `stream` and leave all inputs unchanged. Shapes are per instance. For each instance `b`, read each tensor at offset `b * tensor.count` and write `output.count` elements at offset `b * output.count`. Process all `output.instances` instances independently.
