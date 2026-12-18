# 3/49 Mamba2ReturnFinalState

Compute the forward pass below for each instance and write the result of the last step to `output`.

## Inputs and output

| Argument | Name | Type | Shape |
| --- | --- | --- | --- |
| `inputs[0]` | `signal` | float32 | `[2, 16, 2, 4]` |
| `inputs[1]` | `decay` | float32 | `[2, 16, 2]` |
| `inputs[2]` | `input_map` | float32 | `[2, 16, 2, 4]` |
| `output` | `output` | float32 | `[2, 2, 4, 4]` |

## Formula and calculation

For each sample and head, start with a zero 4×4 matrix `S`. For time steps `t = 0, ..., 15`, decay the previous state and add an outer product.

```text
S[i,j] = exp(decay[t]) * S[i,j] + signal[t,i] * input_map[t,j]
```

After the last update, write the full matrix.

```text
output[b,h,i,j] = S[i,j]
```

The update omits the fixed sample and head indices `b` and `h` for readability.

## CUDA implementation

Implement `void solve(const Tensor* inputs, Tensor output, cudaStream_t stream)` in `solution.cu`. Launch kernels on `stream` and leave all inputs unchanged. Shapes are per instance. For each instance `b`, read each tensor at offset `b * tensor.count` and write `output.count` elements at offset `b * output.count`. Process all `output.instances` instances independently.
