# 2/28 BMM InstanceNorm Sum ResidualAdd Multiply

Compute `x @ bmm.weightᵀ + bmm.bias` for each row. Normalize each row over all 1024 features using population variance and epsilon 1e-5 without an affine transform. Add `y` elementwise and multiply the sum by `y`.

## Inputs and output

| Argument | Name | Type | Shape |
| --- | --- | --- | --- |
| `inputs[0]` | `x` | float32 | `[2, 128]` |
| `inputs[1]` | `y` | float32 | `[2, 1024]` |
| `inputs[2]` | `bmm.weight` | float32 | `[1024, 128]` |
| `inputs[3]` | `bmm.bias` | float32 | `[1024]` |
| `output` | `output` | float32 | `[2, 1024]` |

## CUDA implementation

Implement `void solve(const Tensor* inputs, Tensor output, cudaStream_t stream)` in `solution.cu`. Launch kernels on `stream` and leave all inputs unchanged. Shapes are per instance. For each instance `b`, read each tensor at offset `b * tensor.count` and write `output.count` elements at offset `b * output.count`. Process all `output.instances` instances independently.
