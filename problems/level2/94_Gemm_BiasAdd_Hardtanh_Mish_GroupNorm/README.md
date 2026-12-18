# 2/94 Gemm BiasAdd Hardtanh Mish GroupNorm

Compute `x @ gemm.weightᵀ + gemm.bias` for each row. Add `bias` per feature and clamp to `[-1, 1]`. Apply Mish and group normalization with 256 groups.

Normalize each contiguous group of channels or features within a sample, including any spatial axes. Apply the supplied normalization weight and bias per channel or feature. Use `(v - mean) / sqrt(variance + 1e-5)` with population variance before any affine transform. Use `Mish(v) = v * tanh(log(1 + exp(v)))`.

## Inputs and output

| Argument | Name | Type | Shape |
| --- | --- | --- | --- |
| `inputs[0]` | `x` | float32 | `[2, 128]` |
| `inputs[1]` | `bias` | float32 | `[1024]` |
| `inputs[2]` | `gemm.weight` | float32 | `[1024, 128]` |
| `inputs[3]` | `gemm.bias` | float32 | `[1024]` |
| `inputs[4]` | `groupnorm.weight` | float32 | `[1024]` |
| `inputs[5]` | `groupnorm.bias` | float32 | `[1024]` |
| `output` | `output` | float32 | `[2, 1024]` |

## CUDA implementation

Implement `void solve(const Tensor* inputs, Tensor output, cudaStream_t stream)` in `solution.cu`. Launch kernels on `stream` and leave all inputs unchanged. Shapes are per instance. For each instance `b`, read each tensor at offset `b * tensor.count` and write `output.count` elements at offset `b * output.count`. Process all `output.instances` instances independently.
