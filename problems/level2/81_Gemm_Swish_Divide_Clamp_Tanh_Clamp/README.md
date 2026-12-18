# 2/81 Gemm Swish Divide Clamp Tanh Clamp

Compute `x @ gemm.weightᵀ + gemm.bias` for each row. Apply Swish, divide by 2 and clamp to `[-1, 1]`. Apply tanh and clamp again to `[-1, 1]`.

Use `Swish(v) = v * sigmoid(v)`.

## Inputs and output

| Argument | Name | Type | Shape |
| --- | --- | --- | --- |
| `inputs[0]` | `x` | float32 | `[2, 128]` |
| `inputs[1]` | `gemm.weight` | float32 | `[1024, 128]` |
| `inputs[2]` | `gemm.bias` | float32 | `[1024]` |
| `output` | `output` | float32 | `[2, 1024]` |

## CUDA implementation

Implement `void solve(const Tensor* inputs, Tensor output, cudaStream_t stream)` in `solution.cu`. Launch kernels on `stream` and leave all inputs unchanged. Shapes are per instance. For each instance `b`, read each tensor at offset `b * tensor.count` and write `output.count` elements at offset `b * output.count`. Process all `output.instances` instances independently.
