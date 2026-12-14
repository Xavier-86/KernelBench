# 3/48 Mamba2ReturnY

Implement a compact forward pass using the supplied local weights.

## Tensor layout

| Index | Name | Type | Shape |
| --- | --- | --- | --- |
| `inputs[0]` | signal | float32 | [2, 16, 2, 4] |
| `inputs[1]` | decay | float32 | [2, 16, 2] |
| `inputs[2]` | input_map | float32 | [2, 16, 2, 4] |
| `inputs[3]` | output_map | float32 | [2, 16, 2, 4] |
| `output` | output | float32 | [2, 16, 2, 4] |

## Forward pass

1. Start with a zero state. Multiply the state by exp(decay) and add the outer product of the signal and input map at every step.

[CUDA reference](reference.cu) · [Upstream workload](https://github.com/ScalingIntelligence/KernelBench/blob/main/KernelBench/level3/48_Mamba2ReturnY.py)
