# 3/8 ResNetBasicBlock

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
| `output` | `output` | float32 | `[2, 8, 16, 16]` |

## Forward pass

1. Apply `conv0` to `image` with a 3×3 kernel, stride 1, padding 1 and 1 group.
2. Apply ReLU.
3. Apply `conv2` to step 2 with a 3×3 kernel, stride 1, padding 1 and 1 group.
4. Apply ReLU.
5. Apply `conv4` to step 4 with a 3×3 kernel, stride 1, padding 1 and 1 group.
6. Add the outputs of steps 2 and 5.
7. Apply ReLU.

## CUDA implementation

Implement `void solve(const Tensor* inputs, Tensor output, cudaStream_t stream)` in `solution.cu`. Launch kernels on `stream` and leave all inputs unchanged. Shapes are per instance. For each instance `b`, read each tensor at offset `b * tensor.count` and write `output.count` elements at offset `b * output.count`. Process all `output.instances` instances independently.
