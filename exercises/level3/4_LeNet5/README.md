# 3/4 LeNet5

Implement a compact forward pass using the supplied local weights.

## Tensor layout

| Index | Name | Type | Shape |
| --- | --- | --- | --- |
| `inputs[0]` | image | float32 | [2, 3, 16, 16] |
| `inputs[1]` | conv0_weight | float32 | [8, 3, 5, 5] |
| `inputs[2]` | conv0_bias | float32 | [8] |
| `inputs[3]` | conv3_weight | float32 | [8, 8, 5, 5] |
| `inputs[4]` | conv3_bias | float32 | [8] |
| `inputs[5]` | hidden_weight | float32 | [16, 128] |
| `inputs[6]` | hidden_bias | float32 | [16] |
| `inputs[7]` | classifier_weight | float32 | [10, 16] |
| `inputs[8]` | classifier_bias | float32 | [10] |
| `output` | output | float32 | [2, 10] |

## Forward pass

1. Apply `conv0` with a 5x5 kernel, stride 1, padding 1 and groups 1.
2. Apply ReLU.
3. Compute `pooled`.
4. Apply `conv3` with a 5x5 kernel, stride 1, padding 1 and groups 1.
5. Apply ReLU.
6. Compute `pooled`.
7. Compute `hidden`.
8. Apply ReLU.
9. Apply the final linear classifier.

[CUDA reference](reference.cu) · [Upstream workload](https://github.com/ScalingIntelligence/KernelBench/blob/main/KernelBench/level3/4_LeNet5.py)
