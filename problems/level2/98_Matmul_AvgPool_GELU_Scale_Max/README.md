# 2/98 Matmul AvgPool GELU Scale Max

Compute `x @ matmul.weightᵀ + matmul.bias` for each row. Apply average pooling across each row with kernel 16, stride 16, padding 0 and dilation 1. Apply GELU, multiply by 2 and take the maximum of each row.

Use `GELU(v) = 0.5 * v * (1 + erf(v / sqrt(2)))`.

## Inputs and output

| Argument | Name | Type | Shape |
| --- | --- | --- | --- |
| `inputs[0]` | `x` | float32 | `[2, 128]` |
| `inputs[1]` | `matmul.weight` | float32 | `[1024, 128]` |
| `inputs[2]` | `matmul.bias` | float32 | `[1024]` |
| `output` | `output` | float32 | `[2]` |

## CUDA implementation

Implement `void solve(const Tensor* inputs, Tensor output, cudaStream_t stream)` in `solution.cu`. Launch kernels on `stream` and leave all inputs unchanged. Shapes are per instance. For each instance `b`, read each tensor at offset `b * tensor.count` and write `output.count` elements at offset `b * output.count`. Process all `output.instances` instances independently.
