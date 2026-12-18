# 1/88 MinGPTNewGelu

## Formula and calculation

Apply the function independently at every index `i`. Preserve the input shape.

```text
v = x[i]
output[i] = 0.5 * v * (1 + tanh(sqrt(2/pi) * (v + 0.044715 * v^3)))
```

**Worked example**

```text
x      = [-2, 0, 3]
output ≈ [-0.0454, 0.0000, 2.9964]
```

## Inputs and output

| Argument | Name | Type | Shape |
| --- | --- | --- | --- |
| `inputs[0]` | `x` | float32 | `[2, 257]` |
| `output` | `output` | float32 | `[2, 257]` |

## CUDA implementation

Implement `void solve(const Tensor* inputs, Tensor output, cudaStream_t stream)` in `solution.cu`. Launch kernels on `stream` and leave all inputs unchanged. Shapes are per instance. For each instance `b`, read each tensor at offset `b * tensor.count` and write `output.count` elements at offset `b * output.count`. Process all `output.instances` instances independently.
