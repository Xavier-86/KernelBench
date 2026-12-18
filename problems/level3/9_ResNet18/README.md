# 3/9 ResNet18

Compute the forward pass below for each instance and write the result of the last step to `output`.

## Inputs and output

| Argument | Name | Type | Shape |
| --- | --- | --- | --- |
| `inputs[0]` | `image` | float32 | `[2, 3, 16, 16]` |
| `inputs[1]` | `conv0_weight` | float32 | `[8, 3, 3, 3]` |
| `inputs[2]` | `conv0_bias` | float32 | `[8]` |
| `inputs[3]` | `conv2_weight` | float32 | `[8, 8, 3, 3]` |
| `inputs[4]` | `conv2_bias` | float32 | `[8]` |
| `inputs[5]` | `conv4_weight` | float32 | `[8, 8, 3, 3]` |
| `inputs[6]` | `conv4_bias` | float32 | `[8]` |
| `inputs[7]` | `conv7_weight` | float32 | `[8, 8, 3, 3]` |
| `inputs[8]` | `conv7_bias` | float32 | `[8]` |
| `inputs[9]` | `conv9_weight` | float32 | `[8, 8, 3, 3]` |
| `inputs[10]` | `conv9_bias` | float32 | `[8]` |
| `inputs[11]` | `conv13_weight` | float32 | `[8, 8, 3, 3]` |
| `inputs[12]` | `conv13_bias` | float32 | `[8]` |
| `inputs[13]` | `conv15_weight` | float32 | `[8, 8, 3, 3]` |
| `inputs[14]` | `conv15_bias` | float32 | `[8]` |
| `inputs[15]` | `conv18_weight` | float32 | `[8, 8, 3, 3]` |
| `inputs[16]` | `conv18_bias` | float32 | `[8]` |
| `inputs[17]` | `conv20_weight` | float32 | `[8, 8, 3, 3]` |
| `inputs[18]` | `conv20_bias` | float32 | `[8]` |
| `inputs[19]` | `classifier_weight` | float32 | `[10, 8]` |
| `inputs[20]` | `classifier_bias` | float32 | `[10]` |
| `output` | `output` | float32 | `[2, 10]` |

## Forward pass

For each linear layer, compute `x @ weightᵀ + bias` using the matching parameters.

1. Apply `conv0` to `image` with a 3×3 kernel, stride 1, padding 1 and 1 group.
2. Apply ReLU.
3. Apply `conv2` to step 2 with a 3×3 kernel, stride 1, padding 1 and 1 group.
4. Apply ReLU.
5. Apply `conv4` to step 4 with a 3×3 kernel, stride 1, padding 1 and 1 group.
6. Add the outputs of steps 2 and 5.
7. Apply ReLU.
8. Apply `conv7` to step 7 with a 3×3 kernel, stride 1, padding 1 and 1 group.
9. Apply ReLU.
10. Apply `conv9` to step 9 with a 3×3 kernel, stride 1, padding 1 and 1 group.
11. Add the outputs of steps 7 and 10.
12. Apply ReLU.
13. Apply 2×2 max pooling to step 12 with stride 2 and padding 0.
14. Apply `conv13` to step 13 with a 3×3 kernel, stride 1, padding 1 and 1 group.
15. Apply ReLU.
16. Apply `conv15` to step 15 with a 3×3 kernel, stride 1, padding 1 and 1 group.
17. Add the outputs of steps 13 and 16.
18. Apply ReLU.
19. Apply `conv18` to step 18 with a 3×3 kernel, stride 1, padding 1 and 1 group.
20. Apply ReLU.
21. Apply `conv20` to step 20 with a 3×3 kernel, stride 1, padding 1 and 1 group.
22. Add the outputs of steps 18 and 21.
23. Apply ReLU.
24. Apply 8×8 average pooling to step 23 with stride 8 and padding 0.
25. Apply the final linear classifier.

## CUDA implementation

Implement `void solve(const Tensor* inputs, Tensor output, cudaStream_t stream)` in `solution.cu`. Launch kernels on `stream` and leave all inputs unchanged. Shapes are per instance. For each instance `b`, read each tensor at offset `b * tensor.count` and write `output.count` elements at offset `b * output.count`. Process all `output.instances` instances independently.
