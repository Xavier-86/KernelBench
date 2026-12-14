# 3/2 ShallowWideMLP

Implement a compact forward pass using the supplied local weights.

## Tensor layout

| Index | Name | Type | Shape |
| --- | --- | --- | --- |
| `inputs[0]` | features | float32 | [4, 32] |
| `inputs[1]` | layer0_weight | float32 | [64, 32] |
| `inputs[2]` | layer0_bias | float32 | [64] |
| `inputs[3]` | layer1_weight | float32 | [64, 64] |
| `inputs[4]` | layer1_bias | float32 | [64] |
| `inputs[5]` | classifier_weight | float32 | [8, 64] |
| `inputs[6]` | classifier_bias | float32 | [8] |
| `output` | output | float32 | [4, 8] |

## Forward pass

1. Compute `layer0`.
2. Apply ReLU.
3. Compute `layer1`.
4. Apply ReLU.
5. Apply the final linear classifier.

[CUDA reference](reference.cu) · [Upstream workload](https://github.com/ScalingIntelligence/KernelBench/blob/main/KernelBench/level3/2_ShallowWideMLP.py)
