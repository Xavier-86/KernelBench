# 2/88 Gemm GroupNorm Swish Multiply Swish

Compute `x @ multiply_weightᵀ + multiply_bias` for each row. Apply group normalization with 256 groups and Swish. Multiply by `multiply_weight` per feature and apply Swish again.

Normalize each contiguous group of channels or features within a sample, including any spatial axes. Apply the supplied normalization weight and bias per channel or feature. Use `(v - mean) / sqrt(variance + 1e-5)` with population variance before any affine transform. Use `Swish(v) = v * sigmoid(v)`.

## Inputs and output

| Argument | Name | Type | Shape |
| --- | --- | --- | --- |
| `inputs[0]` | `x` | float32 | `[2, 128]` |
| `inputs[1]` | `multiply_weight` | float32 | `[1024]` |
| `inputs[2]` | `gemm.weight` | float32 | `[1024, 128]` |
| `inputs[3]` | `gemm.bias` | float32 | `[1024]` |
| `inputs[4]` | `group_norm.weight` | float32 | `[1024]` |
| `inputs[5]` | `group_norm.bias` | float32 | `[1024]` |
| `output` | `output` | float32 | `[2, 1024]` |

## CUDA implementation

Implement `void solve(const Tensor* inputs, Tensor output, cudaStream_t stream)` in `solution.cu`. Launch kernels on `stream` and leave all inputs unchanged. Shapes are per instance. For each instance `b`, read each tensor at offset `b * tensor.count` and write `output.count` elements at offset `b * output.count`. Process all `output.instances` instances independently.
