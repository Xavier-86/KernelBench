# 2/45 Gemm Sigmoid LogSumExp

Compute `h = sigmoid(x @ linear1.weightᵀ + linear1.bias)`. Compute `h @ linear2.weightᵀ + linear2.bias` and write the log-sum-exp of each row.

## Inputs and output

| Argument | Name | Type | Shape |
| --- | --- | --- | --- |
| `inputs[0]` | `x` | float32 | `[2, 128]` |
| `inputs[1]` | `linear1.weight` | float32 | `[128, 128]` |
| `inputs[2]` | `linear1.bias` | float32 | `[128]` |
| `inputs[3]` | `linear2.weight` | float32 | `[128, 128]` |
| `inputs[4]` | `linear2.bias` | float32 | `[128]` |
| `output` | `output` | float32 | `[2]` |

## CUDA implementation

Implement `void solve(const Tensor* inputs, Tensor output, cudaStream_t stream)` in `solution.cu`. Launch kernels on `stream` and leave all inputs unchanged. Shapes are per instance. For each instance `b`, read each tensor at offset `b * tensor.count` and write `output.count` elements at offset `b * output.count`. Process all `output.instances` instances independently.
