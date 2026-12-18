# 3/2 ShallowWideMLP

Compute the forward pass below for each instance and write the result of the last step to `output`.

## Inputs and output

| Argument | Name | Type | Shape |
| --- | --- | --- | --- |
| `inputs[0]` | `features` | float32 | `[4, 32]` |
| `inputs[1]` | `layer0_weight` | float32 | `[64, 32]` |
| `inputs[2]` | `layer0_bias` | float32 | `[64]` |
| `inputs[3]` | `layer1_weight` | float32 | `[64, 64]` |
| `inputs[4]` | `layer1_bias` | float32 | `[64]` |
| `inputs[5]` | `classifier_weight` | float32 | `[8, 64]` |
| `inputs[6]` | `classifier_bias` | float32 | `[8]` |
| `output` | `output` | float32 | `[4, 8]` |

## Formula and calculation

For each linear layer, use the weight and bias with the corresponding name. Apply the transform to each row independently.

```text
linear(x)[j] = bias[j] + sum_k x[k] * weight[j,k]
ReLU(x) = max(0, x)
```

## Forward pass

Use `sN` for the result of step `N`. Each step takes the preceding result unless another source is specified. Write `output = s5`.

1. Compute `layer0(features)` with the linear formula.
2. Apply ReLU.
3. Compute `layer1(s2)` with the linear formula.
4. Apply ReLU.
5. Compute `classifier(s4)` for each sample.

## CUDA implementation

Implement `void solve(const Tensor* inputs, Tensor output, cudaStream_t stream)` in `solution.cu`. Launch kernels on `stream` and leave all inputs unchanged. Shapes are per instance. For each instance `b`, read each tensor at offset `b * tensor.count` and write `output.count` elements at offset `b * output.count`. Process all `output.instances` instances independently.
