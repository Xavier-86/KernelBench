# 3/48 Mamba2ReturnY

Compute the forward pass below for each instance and write the result of the last step to `output`.

## Inputs and output

| Argument | Name | Type | Shape |
| --- | --- | --- | --- |
| `inputs[0]` | `signal` | float32 | `[2, 16, 2, 4]` |
| `inputs[1]` | `decay` | float32 | `[2, 16, 2]` |
| `inputs[2]` | `input_map` | float32 | `[2, 16, 2, 4]` |
| `inputs[3]` | `output_map` | float32 | `[2, 16, 2, 4]` |
| `output` | `output` | float32 | `[2, 16, 2, 4]` |

## Formula and calculation

For each sample and head, start with a zero 4×4 matrix `S`. For time steps `t = 0, ..., 15`, decay the previous state and add an outer product.

```text
S[i,j] = exp(decay[t]) * S[i,j] + signal[t,i] * input_map[t,j]
```

After each update, project the state onto the current output map.

```text
output[b,t,h,i] = sum_j S[i,j] * output_map[b,t,h,j]
```

The update omits the fixed sample and head indices `b` and `h` for readability.

## CUDA implementation

Implement `void solve(const Tensor* inputs, Tensor output, cudaStream_t stream)` in `solution.cu`. Launch kernels on `stream` and leave all inputs unchanged. Shapes are per instance. For each instance `b`, read each tensor at offset `b * tensor.count` and write `output.count` elements at offset `b * output.count`. Process all `output.instances` instances independently.
