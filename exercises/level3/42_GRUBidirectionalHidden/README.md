# 3/42 GRUBidirectionalHidden

Implement a compact forward pass using the supplied local weights.

## Tensor layout

| Index | Name | Type | Shape |
| --- | --- | --- | --- |
| `inputs[0]` | sequence | float32 | [8, 2, 8] |
| `inputs[1]` | initial_hidden | float32 | [2, 2, 8] |
| `inputs[2]` | weight_ih | float32 | [2, 24, 8] |
| `inputs[3]` | weight_hh | float32 | [2, 24, 8] |
| `inputs[4]` | bias_ih | float32 | [2, 24] |
| `inputs[5]` | bias_hh | float32 | [2, 24] |
| `output` | output | float32 | [2, 2, 8] |

## Forward pass

1. Update the hidden state with gates ordered reset, update, candidate.

[CUDA reference](reference.cu) · [Upstream workload](https://github.com/ScalingIntelligence/KernelBench/blob/main/KernelBench/level3/42_GRUBidirectionalHidden.py)
