# 3/45 UNetSoftmax

Compute the forward pass below for each instance and write the result of the last step to `output`.

## Inputs and output

| Argument | Name | Type | Shape |
| --- | --- | --- | --- |
| `inputs[0]` | `image` | float32 | `[2, 3, 16, 16]` |
| `inputs[1]` | `conv0_weight` | float32 | `[8, 3, 3, 3]` |
| `inputs[2]` | `conv0_bias` | float32 | `[8]` |
| `inputs[3]` | `conv2_weight` | float32 | `[8, 8, 3, 3]` |
| `inputs[4]` | `conv2_bias` | float32 | `[8]` |
| `inputs[5]` | `conv5_weight` | float32 | `[16, 8, 3, 3]` |
| `inputs[6]` | `conv5_bias` | float32 | `[16]` |
| `inputs[7]` | `conv9_weight` | float32 | `[8, 24, 3, 3]` |
| `inputs[8]` | `conv9_bias` | float32 | `[8]` |
| `inputs[9]` | `conv11_weight` | float32 | `[4, 8, 1, 1]` |
| `inputs[10]` | `conv11_bias` | float32 | `[4]` |
| `output` | `output` | float32 | `[2, 4, 16, 16]` |

## Forward pass

1. Apply `conv0` to `image` with a 3×3 kernel, stride 1, padding 1 and 1 group.
2. Apply ReLU.
3. Apply `conv2` to step 2 with a 3×3 kernel, stride 1, padding 1 and 1 group.
4. Apply ReLU.
5. Apply 2×2 max pooling to step 4 with stride 2 and padding 0.
6. Apply `conv5` to step 5 with a 3×3 kernel, stride 1, padding 1 and 1 group.
7. Apply ReLU.
8. Upsample by two with nearest-neighbor interpolation.
9. Concatenate the outputs of steps 4 and 8 along the channel axis in that order.
10. Apply `conv9` to step 9 with a 3×3 kernel, stride 1, padding 1 and 1 group.
11. Apply ReLU.
12. Apply `conv11` to step 11 with a 1×1 kernel, stride 1, padding 0 and 1 group.
13. Apply softmax over the channel axis.

## CUDA implementation

Implement `void solve(const Tensor* inputs, Tensor output, cudaStream_t stream)` in `solution.cu`. Launch kernels on `stream` and leave all inputs unchanged. Shapes are per instance. For each instance `b`, read each tensor at offset `b * tensor.count` and write `output.count` elements at offset `b * output.count`. Process all `output.instances` instances independently.
