# 2/76 Gemm Add ReLU

Compute `x @ gemm.weightᵀ` for each row. Add `bias` per feature and apply ReLU.

## Inputs and output

| Argument | Name | Type | Shape |
| --- | --- | --- | --- |
| `inputs[0]` | `x` | float32 | `[2, 128]` |
| `inputs[1]` | `bias` | float32 | `[1024]` |
| `inputs[2]` | `gemm.weight` | float32 | `[1024, 128]` |
| `output` | `output` | float32 | `[2, 1024]` |

## CUDA implementation

Implement `void solve(const Tensor* inputs, Tensor output, cudaStream_t stream)` in `solution.cu`. Launch kernels on `stream` and leave all inputs unchanged. Shapes are per instance. For each instance `b`, read each tensor at offset `b * tensor.count` and write `output.count` elements at offset `b * output.count`. Process all `output.instances` instances independently.
