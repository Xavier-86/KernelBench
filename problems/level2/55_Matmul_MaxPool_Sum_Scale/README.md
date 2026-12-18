# 2/55 Matmul MaxPool Sum Scale

Compute `x @ matmul.weightᵀ + matmul.bias` for each row. Apply max pooling across each row with kernel 2, stride 2, padding 0 and dilation 1. Sum each pooled row and multiply by 0.5.

## Inputs and output

| Argument | Name | Type | Shape |
| --- | --- | --- | --- |
| `inputs[0]` | `x` | float32 | `[2, 128]` |
| `inputs[1]` | `matmul.weight` | float32 | `[1024, 128]` |
| `inputs[2]` | `matmul.bias` | float32 | `[1024]` |
| `output` | `output` | float32 | `[2]` |

## CUDA implementation

Implement `void solve(const Tensor* inputs, Tensor output, cudaStream_t stream)` in `solution.cu`. Launch kernels on `stream` and leave all inputs unchanged. Shapes are per instance. For each instance `b`, read each tensor at offset `b * tensor.count` and write `output.count` elements at offset `b * output.count`. Process all `output.instances` instances independently.
