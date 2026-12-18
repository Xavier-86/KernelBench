# 3/6 GoogleNetInceptionModule

Compute the forward pass below for each instance and write the result of the last step to `output`.

## Inputs and output

| Argument | Name | Type | Shape |
| --- | --- | --- | --- |
| `inputs[0]` | `image` | float32 | `[2, 3, 16, 16]` |
| `inputs[1]` | `conv0_weight` | float32 | `[8, 3, 3, 3]` |
| `inputs[2]` | `conv0_bias` | float32 | `[8]` |
| `inputs[3]` | `conv2_weight` | float32 | `[4, 8, 1, 1]` |
| `inputs[4]` | `conv2_bias` | float32 | `[4]` |
| `inputs[5]` | `conv4_weight` | float32 | `[4, 8, 1, 1]` |
| `inputs[6]` | `conv4_bias` | float32 | `[4]` |
| `inputs[7]` | `conv6_weight` | float32 | `[4, 4, 3, 3]` |
| `inputs[8]` | `conv6_bias` | float32 | `[4]` |
| `inputs[9]` | `conv8_weight` | float32 | `[4, 8, 1, 1]` |
| `inputs[10]` | `conv8_bias` | float32 | `[4]` |
| `inputs[11]` | `conv10_weight` | float32 | `[4, 4, 5, 5]` |
| `inputs[12]` | `conv10_bias` | float32 | `[4]` |
| `inputs[13]` | `conv14_weight` | float32 | `[4, 8, 1, 1]` |
| `inputs[14]` | `conv14_bias` | float32 | `[4]` |
| `output` | `output` | float32 | `[2, 16, 16, 16]` |

## Forward pass

1. Apply `conv0` to `image` with a 3×3 kernel, stride 1, padding 1 and 1 group.
2. Apply ReLU.
3. Apply `conv2` to step 2 with a 1×1 kernel, stride 1, padding 0 and 1 group.
4. Apply ReLU.
5. Apply `conv4` to step 2 with a 1×1 kernel, stride 1, padding 0 and 1 group.
6. Apply ReLU.
7. Apply `conv6` to step 6 with a 3×3 kernel, stride 1, padding 1 and 1 group.
8. Apply ReLU.
9. Apply `conv8` to step 2 with a 1×1 kernel, stride 1, padding 0 and 1 group.
10. Apply ReLU.
11. Apply `conv10` to step 10 with a 5×5 kernel, stride 1, padding 2 and 1 group.
12. Apply ReLU.
13. Apply 3×3 max pooling to step 2 with stride 1 and padding 1.
14. Concatenate the outputs of steps 4 and 8 along the channel axis in that order.
15. Apply `conv14` to step 13 with a 1×1 kernel, stride 1, padding 0 and 1 group.
16. Apply ReLU.
17. Concatenate the outputs of steps 12 and 16 along the channel axis in that order.
18. Concatenate the outputs of steps 14 and 17 along the channel axis in that order.

## CUDA implementation

Implement `void solve(const Tensor* inputs, Tensor output, cudaStream_t stream)` in `solution.cu`. Launch kernels on `stream` and leave all inputs unchanged. Shapes are per instance. For each instance `b`, read each tensor at offset `b * tensor.count` and write `output.count` elements at offset `b * output.count`. Process all `output.instances` instances independently.
