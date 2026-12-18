# 3/3 DeepNarrowMLP

Compute the forward pass below for each instance and write the result of the last step to `output`.

## Inputs and output

| Argument | Name | Type | Shape |
| --- | --- | --- | --- |
| `inputs[0]` | `features` | float32 | `[4, 32]` |
| `inputs[1]` | `layer0_weight` | float32 | `[8, 32]` |
| `inputs[2]` | `layer0_bias` | float32 | `[8]` |
| `inputs[3]` | `layer1_weight` | float32 | `[8, 8]` |
| `inputs[4]` | `layer1_bias` | float32 | `[8]` |
| `inputs[5]` | `layer2_weight` | float32 | `[8, 8]` |
| `inputs[6]` | `layer2_bias` | float32 | `[8]` |
| `inputs[7]` | `layer3_weight` | float32 | `[8, 8]` |
| `inputs[8]` | `layer3_bias` | float32 | `[8]` |
| `inputs[9]` | `layer4_weight` | float32 | `[8, 8]` |
| `inputs[10]` | `layer4_bias` | float32 | `[8]` |
| `inputs[11]` | `layer5_weight` | float32 | `[8, 8]` |
| `inputs[12]` | `layer5_bias` | float32 | `[8]` |
| `inputs[13]` | `classifier_weight` | float32 | `[8, 8]` |
| `inputs[14]` | `classifier_bias` | float32 | `[8]` |
| `output` | `output` | float32 | `[4, 8]` |

## Formula and calculation

For each linear layer, use the weight and bias with the corresponding name. Apply the transform to each row independently.

```text
linear(x)[j] = bias[j] + sum_k x[k] * weight[j,k]
ReLU(x) = max(0, x)
```

## Forward pass

Use `sN` for the result of step `N`. Each step takes the preceding result unless another source is specified. Write `output = s13`.

1. Compute `layer0(features)` with the linear formula.
2. Apply ReLU.
3. Compute `layer1(s2)` with the linear formula.
4. Apply ReLU.
5. Compute `layer2(s4)` with the linear formula.
6. Apply ReLU.
7. Compute `layer3(s6)` with the linear formula.
8. Apply ReLU.
9. Compute `layer4(s8)` with the linear formula.
10. Apply ReLU.
11. Compute `layer5(s10)` with the linear formula.
12. Apply ReLU.
13. Compute `classifier(s12)` for each sample.

## CUDA implementation

Implement `void solve(const Tensor* inputs, Tensor output, cudaStream_t stream)` in `solution.cu`. Launch kernels on `stream` and leave all inputs unchanged. Shapes are per instance. For each instance `b`, read each tensor at offset `b * tensor.count` and write `output.count` elements at offset `b * output.count`. Process all `output.instances` instances independently.
