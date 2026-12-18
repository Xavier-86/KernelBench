# 1/97 ScaledDotProductAttention

For each sample and head, compute `softmax(Q @ Kᵀ / sqrt(32)) @ V`. Normalize each query across all 64 keys without masking.

## Inputs and output

| Argument | Name | Type | Shape |
| --- | --- | --- | --- |
| `inputs[0]` | `Q` | float32 | `[2, 2, 64, 32]` |
| `inputs[1]` | `K` | float32 | `[2, 2, 64, 32]` |
| `inputs[2]` | `V` | float32 | `[2, 2, 64, 32]` |
| `output` | `output` | float32 | `[2, 2, 64, 32]` |

## CUDA implementation

Implement `void solve(const Tensor* inputs, Tensor output, cudaStream_t stream)` in `solution.cu`. Launch kernels on `stream` and leave all inputs unchanged. Shapes are per instance. For each instance `b`, read each tensor at offset `b * tensor.count` and write `output.count` elements at offset `b * output.count`. Process all `output.instances` instances independently.
