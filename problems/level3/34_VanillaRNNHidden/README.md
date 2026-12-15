# 3/34 VanillaRNNHidden

Implement a compact forward pass using the supplied local weights.

## Tensor layout

| Index | Name | Type | Shape |
| --- | --- | --- | --- |
| `inputs[0]` | sequence | float32 | [8, 2, 8] |
| `inputs[1]` | initial_hidden | float32 | [1, 2, 8] |
| `inputs[2]` | weight_ih | float32 | [1, 8, 8] |
| `inputs[3]` | weight_hh | float32 | [1, 8, 8] |
| `inputs[4]` | bias_ih | float32 | [1, 8] |
| `inputs[5]` | bias_hh | float32 | [1, 8] |
| `inputs[6]` | readout_weight | float32 | [4, 8] |
| `inputs[7]` | readout_bias | float32 | [4] |
| `output` | output | float32 | [8, 2, 4] |

## Forward pass

1. Apply the input and hidden affine transforms and take tanh.
2. Apply the readout weight and bias.

[CUDA reference](reference.cu) · [Upstream workload](https://github.com/ScalingIntelligence/KernelBench/blob/main/KernelBench/level3/34_VanillaRNNHidden.py)
